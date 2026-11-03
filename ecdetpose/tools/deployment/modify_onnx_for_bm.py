#!/usr/bin/env python3
"""Lower supported opset-18 graphs to opset 17 for TPU-MLIR 1.24."""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def lower_scatter_add(model):
    """Use a destination mask and sum, including repeated/negative indices."""
    inferred = onnx.shape_inference.infer_shapes(model)
    info = {v.name: v.type.tensor_type for v in
            list(inferred.graph.value_info) + list(inferred.graph.input)}
    nodes = []
    for node in model.graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.domain or node.op_type != "ScatterElements" or attrs.get("reduction") != b"add":
            nodes.append(node)
            continue
        tensor = info[node.input[0]]
        rank = len(tensor.shape.dim)
        axis = attrs.get("axis", 0) % rank
        size = tensor.shape.dim[axis].dim_value
        if size <= 0:
            raise ValueError(f"{node.name}: scatter destination axis must be static")
        prefix = node.output[0] + "_compat"

        def constant(suffix, value):
            name = prefix + suffix
            model.graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
            return name

        def op(kind, inputs, suffix, **kwargs):
            output = prefix + suffix
            nodes.append(helper.make_node(kind, inputs, [output], name=output, **kwargs))
            return output

        # Insert the destination dimension immediately before the update axis.
        axes = constant('_axes', np.array([axis], dtype=np.int64))
        indices = op('Unsqueeze', [node.input[1], axes], '_indices')
        updates = op('Unsqueeze', [node.input[2], axes], '_updates')
        zero_i = constant('_zero_i', np.array(0, dtype=np.int64))
        extent = constant('_extent', np.array(size, dtype=np.int64))
        negative = op('Less', [indices, zero_i], '_negative')
        adjusted = op('Add', [indices, extent], '_adjusted')
        indices = op('Where', [negative, adjusted, indices], '_normalized')
        shape = [1] * (rank + 1)
        shape[axis] = size
        destinations = constant('_destinations', np.arange(size, dtype=np.int64).reshape(shape))
        mask = op('Equal', [indices, destinations], '_mask')
        dtype = helper.tensor_dtype_to_np_dtype(tensor.elem_type)
        zero = constant('_zero', np.array(0, dtype=dtype))
        masked = op('Where', [mask, updates, zero], '_masked')
        reduce_axes = constant('_reduce_axes', np.array([axis + 1], dtype=np.int64))
        summed = op('ReduceSum', [masked, reduce_axes], '_sum', keepdims=0)
        nodes.append(helper.make_node('Add', [node.input[0], summed], list(node.output), name=node.name))
        print(f"lowered ScatterElements(add): {node.name}", file=sys.stderr)
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def prepare(source: Path, destination: Path) -> Path:
    model = onnx.load(str(source))
    opset = next(item for item in model.opset_import if item.domain == "")
    if opset.version != 18:
        return source

    constants = {item.name: numpy_helper.to_array(item)
                 for item in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant" and not node.domain:
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if "value" in attrs:
                constants[node.output[0]] = numpy_helper.to_array(attrs["value"])

    reductions = {"ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd",
                  "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp",
                  "ReduceSumSquare"}
    changed = 0
    for node in model.graph.node:
        if node.domain:
            continue
        old = onnx.defs.get_schema(node.op_type, 17)
        new = onnx.defs.get_schema(node.op_type, 18)
        if old.since_version == new.since_version:
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type in reductions:
            axes = None
            if len(node.input) > 1 and node.input[1]:
                if node.input[1] not in constants:
                    raise ValueError(f"{node.name}: dynamic reduction axes cannot be lowered")
                axes = constants[node.input[1]].reshape(-1).tolist()
            if attrs.get("noop_with_empty_axes", 0) and not axes:
                node.op_type = "Identity"
                del node.attribute[:]
            else:
                retained = [a for a in node.attribute if a.name != "noop_with_empty_axes"]
                del node.attribute[:]
                node.attribute.extend(retained)
                if axes:
                    node.attribute.append(helper.make_attribute("axes", axes))
            del node.input[1:]
            changed += 1
        elif node.op_type == "Split":
            if "num_outputs" in attrs:
                raise ValueError(f"{node.name}: Split num_outputs requires explicit split sizes")
        elif node.op_type == "Resize":
            defaults = {"antialias": 0, "axes": None,
                        "keep_aspect_ratio_policy": b"stretch"}
            for name, default in defaults.items():
                if name in attrs and attrs[name] != default:
                    raise ValueError(f"{node.name}: unsupported Resize {name}")
            retained = [a for a in node.attribute if a.name not in defaults]
            del node.attribute[:]
            node.attribute.extend(retained)
        elif node.op_type in {"ScatterND", "ScatterElements"}:
            if attrs.get("reduction", b"none") in {b"min", b"max"}:
                raise ValueError(f"{node.name}: unsupported scatter reduction")
        else:
            raise ValueError(f"{node.name}: cannot safely lower {node.op_type} to opset 17")

    opset.version = 17
    lower_scatter_add(model)
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(destination))
    print(f"opset 18 -> 17: converted {changed} reductions: {destination}", file=sys.stderr)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(prepare(args.source, args.destination))
