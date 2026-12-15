import onnx, sys
m = onnx.load(sys.argv[1])
for i in m.graph.input: print("IN", i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim])
for o in m.graph.output: print("OUT", o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim])
for n in m.graph.node: print(n.op_type, n.name, list(n.input), list(n.output))
print("opset", [(o.domain, o.version) for o in m.opset_import])
