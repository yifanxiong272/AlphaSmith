"""Tools: small typed functions that a workflow's `invoke` nodes call and that its model nodes register.

A tool definition is plain JSON data: typed parameters, defaults for some of them, and a body that applies one
function to parameters and literals. The reference evaluates the body directly (`run`); a framework is given a
Python function compiled from it, with a real signature (`build_callable`), so that binding the arguments and
filling the defaults are the work of Python and of the framework's tool support.

In order: the functions a body may apply, a definition's type, calls, registered tools, evaluation, and the
compiled function.
"""

import ast
import operator

from .contracts import Contract, InjectedFailure, Invalid, Type, plain_name, require, writable


# --- The functions a body may apply -----------------------------------------------------------------------------------

class ToolFailure(InjectedFailure):
    """A generated tool failing on its arguments. An agent loop answers it to the model as an error
    result, so it never fails the program."""

    def __init__(self, effect: str = "tool:failed"):
        super().__init__(effect)


def failed():
    raise ToolFailure()


def guard(value):
    if value < 0:
        raise ToolFailure()
    return value


FUNCTIONS = {
    "add": ((int, int), int, operator.add),
    "sub": ((int, int), int, operator.sub),
    "lt": ((int, int), bool, operator.lt),
    "eq": (None, bool, operator.eq),  # Two operands of the same scalar type.
    "not": ((bool,), bool, operator.not_),
    "concat": ((str, str), str, operator.add),
    "render": ((int,), str, str),
    "length": ((str,), int, len),
    "guard": ((int,), int, guard),  # Fails on a negative argument; only tools a model calls use it.
}
FAILING = frozenset({"guard"})
TYPES = {t.python_type: t for t in Type}
# Tool-call interceptors: none, pass through, increment supplied integers, or answer the zero value.
INTERCEPTORS = ("none", "forward", "shift_int", "zero")


# --- A definition's type ----------------------------------------------------------------------------------------------

def operand_type(arg, schema):
    if isinstance(arg, dict):
        require(set(arg) == {"var"} and isinstance(arg["var"], str), "invalid variable")
        require(arg["var"] in schema, "unbound variable")
        return schema[arg["var"]], {arg["var"]: schema[arg["var"]]}
    require(type(arg) in TYPES and TYPES[type(arg)].accepts(arg), "unsupported literal")
    return TYPES[type(arg)], {}


def definition_type(tool):
    require(isinstance(tool, dict) and set(tool) == {"params", "defaults", "body"}, "invalid tool definition")
    params, defaults, body = tool["params"], tool["defaults"], tool["body"]
    require(isinstance(params, dict) and isinstance(defaults, dict), "invalid tool signature")
    require(all(isinstance(k, str) and k.startswith("p") and k[1:].isascii() and k[1:].isdigit()
                for k in params), "tool parameters must be p followed by digits")
    require(all(t in tuple(Type) for t in params.values()), "unsupported parameter type")
    schema = {k: Type(t) for k, t in params.items()}
    require(defaults.keys() <= schema.keys(), "default for unknown parameter")
    require(all(schema[k].accepts(v) for k, v in defaults.items()), "ill-typed default")
    require(isinstance(body, dict) and set(body) == {"op", "args"}, "invalid tool body")
    require(isinstance(body["op"], str) and body["op"] in FUNCTIONS, "unknown payload function")
    require(isinstance(body["args"], list), "invalid payload operands")
    signature, output, _ = FUNCTIONS[body["op"]]
    operands = [operand_type(a, schema) for a in body["args"]]
    types = tuple(t.python_type for t, _ in operands)
    require(types == signature if signature else len(types) == 2 and types[0] is types[1], "payload signature mismatch")
    used = {k for _, inputs in operands for k in inputs}
    require(used == set(params), "every tool parameter must occur in its body")
    return schema, TYPES[output]


# --- A call that the workflow makes itself (`invoke`) -----------------------------------------------------------------

def infer_call(call, available):
    require(isinstance(call, dict) and set(call) == {"tool", "args", "dst"}, "invalid tool call")
    params, output = definition_type(call["tool"])
    require(call["tool"]["body"]["op"] not in FAILING, "a tool invoked by the program itself cannot fail")
    args, dst = call["args"], call["dst"]
    require(isinstance(args, dict) and args.keys() <= params.keys(), "unknown tool argument")
    require(params.keys() <= args.keys() | call["tool"]["defaults"].keys(), "missing required tool argument")
    inputs = {}
    for key, arg in args.items():
        dtype, needed = operand_type(arg, available)
        require(dtype == params[key], "tool argument type mismatch")
        inputs.update(needed)
    require(plain_name(dst), "invalid tool destination")
    return Contract(inputs, {dst: output}, frozenset())


def valid_call(call, available):
    try:
        infer_call(call, available)
        return True
    except Invalid:
        return False


def bind_arguments(rng, params, defaults, available):
    """Bind each parameter to a typed state field or literal; defaulted ones may be omitted."""
    args = {}
    for key, dtype in params.items():
        if key in defaults and rng.getrandbits(1):
            continue
        sources = [{"var": name} for name, kind in available.items() if kind == dtype]
        args[key] = rng.choice([*sources, dtype.sample(rng)])
    return args


def generate_call(rng, available, targets=(), failing=False):
    """Type-directed synthesis from function signatures, not named scenarios."""
    op = rng.choice(tuple(name for name in FUNCTIONS if failing or name not in FAILING))
    signature, output, _ = FUNCTIONS[op]
    if signature is None:
        signature = (rng.choice(tuple(TYPES)),) * 2
    params, operands = {}, []
    for python_type in signature:
        dtype = TYPES[python_type]
        prior = [k for k, t in params.items() if t == dtype]
        kind = rng.choice(("new", "literal", "reuse") if prior else ("new", "literal"))
        if kind == "literal":
            operands.append(dtype.sample(rng))
        else:
            key = rng.choice(prior) if kind == "reuse" else f"p{len(params)}"
            params[key] = dtype
            operands.append({"var": key})
    defaults = {k: t.sample(rng) for k, t in params.items() if rng.getrandbits(1)}
    args = bind_arguments(rng, params, defaults, available)
    destinations = writable(TYPES[output], available, targets)
    require(bool(destinations), "no compatible tool destination")
    call = {"tool": {"params": dict(params), "defaults": defaults, "body": {"op": op, "args": operands}},
            "args": args, "dst": rng.choice(destinations)}
    if not failing:  # A call the program makes itself; a model's tools are checked as registrations.
        infer_call(call, available)
    return call


# --- The tools that a model node registers ----------------------------------------------------------------------------

def registrations(rng, available):
    """Two generated tools, registered under their names (a generation budget; any number is legal)."""
    return [{"name": f"t{i}", "definition": generate_call(rng, available, failing=True)["tool"]} for i in range(2)]


def check_registrations(tools):
    require(isinstance(tools, list) and bool(tools), "at least one registered tool is required")
    definitions = {}
    for tool in tools:
        require(isinstance(tool, dict) and set(tool) == {"name", "definition"}, "invalid registered tool")
        # Names are labels, as parameters are: none takes a name a framework or a generated body keeps for itself.
        require(isinstance(tool["name"], str) and tool["name"].startswith("t") and tool["name"][1:].isascii()
                and tool["name"][1:].isdigit() and tool["name"] not in definitions,
                "tool names must be distinct, t followed by digits")
        definition_type(tool["definition"])
        definitions[tool["name"]] = tool["definition"]
    return definitions


# --- Evaluation, as the reference does it -----------------------------------------------------------------------------

def intercepted(definition, args, mode):
    """A tool call's result under an interceptor; `args` are the call's own (defaults stay omitted)."""
    if mode == "zero":
        return definition_type(definition)[1].python_type()
    return run(definition, shift_int(args) if mode == "shift_int" else args)


def shift_int(args):
    """The shift_int interceptor: increment explicitly supplied integers (not Booleans)."""
    return {key: value + 1 if type(value) is int else value for key, value in args.items()}


def tool_name(uid):
    """Native registration name of a node's generated tool."""
    return "tool_" + uid.replace(".", "_")


def arguments(bindings, state):
    """Resolve only supplied bindings; never fill defaults on the native path."""
    return {k: state[v["var"]] if isinstance(v, dict) else v for k, v in bindings.items()}


def run(definition, args):
    """Reference evaluation of a tool on its supplied arguments, filling defaults."""
    bound = {**definition["defaults"], **args}
    body = definition["body"]
    return FUNCTIONS[body["op"]][2](*[bound[a["var"]] if isinstance(a, dict) else a for a in body["args"]])


def evaluate(call, state):
    return {call["dst"]: run(call["tool"], arguments(call["args"], state))}


# --- The function a framework is given --------------------------------------------------------------------------------

def function_source(tool, name):
    """A tool as the syntax tree of a Python function `name`: keyword parameters with their types and defaults, and
    a body that returns the tool's expression. The body may call `failed`, which the function's namespace provides."""
    params, output = definition_type(tool)
    body = tool["body"]
    args = [ast.Name(id=a["var"], ctx=ast.Load()) if isinstance(a, dict) else ast.Constant(a) for a in body["args"]]
    # Separate native expressions from the reference's operator functions.
    emit = {
        "add": lambda a, b: ast.BinOp(a, ast.Add(), b),
        "sub": lambda a, b: ast.BinOp(a, ast.Sub(), b),
        "lt": lambda a, b: ast.Compare(a, [ast.Lt()], [b]),
        "eq": lambda a, b: ast.Compare(a, [ast.Eq()], [b]),
        "not": lambda a: ast.UnaryOp(ast.Not(), a),
        "concat": lambda a, b: ast.BinOp(a, ast.Add(), b),
        "render": lambda a: ast.Call(ast.Name("str", ast.Load()), [a], []),
        "length": lambda a: ast.Call(ast.Name("len", ast.Load()), [a], []),
        "guard": lambda a: ast.IfExp(ast.Compare(a, [ast.Lt()], [ast.Constant(0)]),
                                     ast.Call(ast.Name("failed", ast.Load()), [], []), a),
    }
    definition = ast.FunctionDef(name=name, args=ast.arguments(posonlyargs=[], args=[], vararg=None,
        kwonlyargs=[ast.arg(arg=k, annotation=ast.Name(t.value, ast.Load())) for k, t in params.items()],
        kw_defaults=[ast.Constant(tool["defaults"][k]) if k in tool["defaults"] else None for k in params],
        kwarg=None, defaults=[]), body=[ast.Expr(ast.Constant("Generated deterministic tool.")),
        ast.Return(emit[body["op"]](*args))], decorator_list=[], returns=ast.Name(output.value, ast.Load()), type_params=[])
    return ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))


def build_callable(tool, name="generated_tool"):
    """Compile a closed AST, not arbitrary source or the reference evaluator."""
    require(name.isidentifier() and not name.startswith("__"), "invalid generated tool name")
    # Defined under a name of its own, which no registered name can take from the helpers its body calls
    # (`len`, `str`, `failed`), and registered under `name`.
    namespace = {"__builtins__": {"int": int, "bool": bool, "str": str, "len": len}, "__name__": "agentsmith.generated",
                 "failed": failed}
    exec(compile(function_source(tool, "generated"), "<generated-tool>", "exec"), namespace)
    function = namespace["generated"]
    function.__name__ = function.__qualname__ = name
    return function
