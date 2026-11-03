#!/usr/bin/env python3
"""Prepare ONNX models for CANN 8 ATC parsing and BodyPose accumulation.

In particular, ReduceMax/Min/Mean-18 have an axes input, while their
opset-17 counterparts use an attribute. Never just relabel the opset.
BodyPose ScatterElements(add) also needs an equivalent accumulation graph:
CANN 8 can compile this operator yet return zero keypoints on the device.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def replace_scatter_add(model):
    """Replace BodyPose's zero-based row accumulators (CANN 8 drops updates).

    Each accumulator has shape [B, D] or [B, D, F] and axis=1. Compare
    destination row IDs with each update index, select the corresponding
    updates, then sum. Repeated and negative indices retain scatter-add
    semantics; changing reduction to assignment would lose repeated updates.
    """
    producers = {v: n for n in model.graph.node for v in n.output}
    constants = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "Constant" and "value" in attributes(n):
            constants[n.output[0]] = numpy_helper.to_array(attributes(n)["value"])
    nodes = []
    count = 0
    used = {v for n in model.graph.node for v in list(n.input) + list(n.output)}
    for node in model.graph.node:
        attrs = attributes(node)
        if (node.domain not in ("", "ai.onnx") or node.op_type != "ScatterElements"
                or attrs.get("reduction") != b"add"):
            nodes.append(node)
            continue
        base = producers.get(node.input[0])
        shape = producers.get(base.input[0]) if base is not None else None
        if (attrs.get("axis", 0) != 1 or base is None or base.op_type != "ConstantOfShape"
                or shape is None or shape.op_type != "Concat"
                or attributes(shape).get("axis") != 0 or len(shape.input) not in (2, 3)
                or any(v not in constants or constants[v].size != 1 for v in shape.input[1:])):
            raise ValueError("%s: unsupported scatter-add layout; expected zero row accumulator" % node.name)
        value = attributes(base).get("value")
        if value is None or np.any(numpy_helper.to_array(value) != 0):
            raise ValueError("%s: accumulator must be initialized to zero" % node.name)
        rank = len(shape.input)
        rows = int(constants[shape.input[1]].item())
        dtype = numpy_helper.to_array(value).dtype
        tag = node.name + "_atc_add"

        def const(suffix, array):
            name = tag + suffix
            if name in used:
                raise ValueError("Generated tensor name already exists: %s" % name)
            used.add(name)
            model.graph.initializer.append(numpy_helper.from_array(np.asarray(array), name))
            return name

        destinations = const("_rows", np.arange(rows, dtype=np.int64).reshape(
            [1, rows, 1] + [1] * (rank - 2)))
        row_count = const("_row_count", np.array(rows, dtype=np.int64))
        zero_index = const("_zero_index", np.array(0, dtype=np.int64))
        zero_value = const("_zero_value", np.array(0, dtype=dtype))
        insert_axis = const("_insert_axis", np.array([1], dtype=np.int64))
        sum_axis = const("_sum_axis", np.array([2], dtype=np.int64))

        def emit(op, inputs, suffix, **kwargs):
            out = tag + suffix
            nodes.append(helper.make_node(op, inputs, [out], name=out, **kwargs))
            return out

        negative = emit("Less", [node.input[1], zero_index], "_negative")
        wrapped = emit("Add", [node.input[1], row_count], "_wrapped")
        indices = emit("Where", [negative, wrapped, node.input[1]], "_indices")
        indices = emit("Unsqueeze", [indices, insert_axis], "_indices_expanded")
        mask = emit("Equal", [destinations, indices], "_mask")
        updates = emit("Unsqueeze", [node.input[2], insert_axis], "_updates")
        selected = emit("Where", [mask, updates, zero_value], "_selected")
        nodes.append(helper.make_node("ReduceSum", [selected, sum_axis], list(node.output),
                                      name=tag + "_sum", keepdims=0))
        count += 1
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return count


def replace_half_pixel_resize(model):
    """Preserve fixed half_pixel linear interpolation on CANN 8."""
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(inferred.graph.value_info) + list(inferred.graph.input)
              + list(inferred.graph.output)}
    nodes, count = [], 0
    for node in model.graph.node:
        attrs = attributes(node)
        if (node.op_type != 'Resize' or attrs.get('mode') != b'linear'
                or attrs.get('coordinate_transformation_mode') != b'half_pixel'):
            nodes.append(node)
            continue
        src, dst = shapes.get(node.input[0], []), shapes.get(node.output[0], [])
        if len(src) != 4 or len(dst) != 4 or not all(src[2:] + dst[2:]):
            raise ValueError('%s: fixed spatial dimensions required' % node.name)
        batch = model.graph.input[0].type.tensor_type.shape.dim[0].dim_value
        if batch == 1:
            ih, iw = src[2:]
            oh, ow = dst[2:]
            y = np.clip((np.arange(oh) + .5) * ih / oh - .5, 0, ih - 1)
            x = np.clip((np.arange(ow) + .5) * iw / ow - .5, 0, iw - 1)
            xx, yy = np.meshgrid((x + .5) * 2 / iw - 1, (y + .5) * 2 / ih - 1)
            grid = np.stack([xx, yy], -1)[None].astype(np.float32)
            name = node.name + '_half_pixel_grid'
            model.graph.initializer.append(numpy_helper.from_array(grid, name))
            nodes.append(helper.make_node('GridSample', [node.input[0], name],
                         list(node.output), name=node.name, mode='bilinear',
                         padding_mode='zeros', align_corners=0))
            count += 1
            continue
        current = node.input[0]
        for axis in (2, 3):
            before, after = src[axis], dst[axis]
            if before == after:
                continue
            tag = node.name + '_half_pixel_%d' % axis
            coords = np.clip((np.arange(after, dtype=np.float64) + .5)
                             * before / after - .5, 0, before - 1)
            low = coords.astype(np.int64)
            shape = [1] * 4
            shape[axis] = after
            values = {'lo': low, 'hi': np.minimum(low + 1, before - 1),
                      'weight': (coords - low).astype(np.float32).reshape(shape)}
            for key, value in values.items():
                model.graph.initializer.append(numpy_helper.from_array(value, tag + '_' + key))
            def emit(op, inputs, suffix, **kw):
                out = tag + '_' + suffix
                nodes.append(helper.make_node(op, inputs, [out], name=out, **kw))
                return out
            lo = emit('Gather', [current, tag + '_lo'], 'lower', axis=axis)
            hi = emit('Gather', [current, tag + '_hi'], 'upper', axis=axis)
            diff = emit('Sub', [hi, lo], 'difference')
            weighted = emit('Mul', [diff, tag + '_weight'], 'weighted')
            current = emit('Add', [lo, weighted], 'result')
        nodes.append(helper.make_node('Identity', [current], list(node.output), name=node.name))
        count += 1
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return count


def prepare(model):
    versions = [o for o in model.opset_import if o.domain in ("", "ai.onnx")]
    if len(versions) != 1:
        raise ValueError("Expected exactly one ONNX main-domain opset")
    version = versions[0].version
    if version <= 17:
        return 0
    if version != 18:
        raise ValueError("Only opset 18 -> 17 is supported; got %s" % version)
    if getattr(model, "functions", ()) or any(
        a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
        for n in model.graph.node for a in n.attribute
    ):
        raise ValueError("Models with local functions or subgraphs are not supported")

    constants = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for node in model.graph.node:
        if node.domain not in ("", "ai.onnx") or node.op_type != "Constant":
            continue
        attrs = attributes(node)
        if "value" in attrs:
            constants[node.output[0]] = numpy_helper.to_array(attrs["value"])
        elif "value_ints" in attrs:
            constants[node.output[0]] = np.asarray(attrs["value_ints"], dtype=np.int64)

    changed = 0
    for node in model.graph.node:
        if node.domain not in ("", "ai.onnx"):
            continue
        attrs = attributes(node)
        remove_attrs = set()
        if node.op_type in ("ReduceMax", "ReduceMin", "ReduceMean",
                            "ReduceProd", "ReduceL1", "ReduceL2",
                            "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare"):
            axes = None
            if len(node.input) > 1 and node.input[1]:
                axes = constants.get(node.input[1])
                if axes is None:
                    raise ValueError("%s: axes must be constant" % node.name)
                if axes.ndim != 1 or axes.dtype != np.int64:
                    raise ValueError("%s: axes must be a 1D int64 tensor" % node.name)
            del node.input[1:]
            remove_attrs.add("noop_with_empty_axes")
            if (axes is None or axes.size == 0) and attrs.get("noop_with_empty_axes", 0):
                node.op_type = "Identity"
                del node.attribute[:]
            elif axes is not None and axes.size:
                node.attribute.append(helper.make_attribute("axes", axes.tolist()))
            changed += 1
        elif node.op_type == "Split":
            # Opset 18 permits an uneven last split with num_outputs.
            if "num_outputs" in attrs:
                raise ValueError("%s: Split num_outputs needs explicit split sizes" % node.name)
        elif node.op_type == "Resize":
            defaults = {"antialias": 0, "axes": None,
                        "keep_aspect_ratio_policy": b"stretch"}
            for name, default in defaults.items():
                if name in attrs and attrs[name] != default:
                    raise ValueError("%s: Resize %s cannot be lowered" % (node.name, name))
            remove_attrs.update(defaults)
        elif node.op_type in ("ScatterND", "ScatterElements"):
            if attrs.get("reduction", b"none") not in (b"none", b"add", b"mul"):
                raise ValueError("%s: reduction is not supported by opset 17" % node.name)
        if remove_attrs:
            kept = [a for a in node.attribute if a.name not in remove_attrs]
            del node.attribute[:]
            node.attribute.extend(kept)
    versions[0].version = 17
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=None, help="specialize input batch")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Output must differ from the original ONNX path")
    model = onnx.load(str(args.input))
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("batch-size must be positive")
        model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = args.batch_size
    changed = prepare(model)
    scatters = replace_scatter_add(model)
    resizes = replace_half_pixel_resize(model)
    if onnx.defs.onnx_opset_version() >= max(
        o.version for o in model.opset_import if o.domain in ("", "ai.onnx")
    ) and model.ir_version <= onnx.IR_VERSION:
        onnx.checker.check_model(model)
    else:
        print("[WARN] Installed ONNX %s is too old for schema validation; "
              "use ONNX >= 1.14 in a separate environment for validation." % onnx.__version__)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    print("[INFO] ATC ONNX: %s (converted %d reductions)" % (args.output, changed))
    print("[INFO] Replaced %d ScatterElements add accumulators" % scatters)
    print("[INFO] Replaced %d half_pixel Resize operators" % resizes)


if __name__ == "__main__":
    main()
