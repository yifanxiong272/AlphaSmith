"""The atoms of an exported application: what a node does with its state, as `js/server.mjs` and `runtime.py` run
it.

Each atom gives the JavaScript statements of a node function over `state`, the workflow's fields, and `config`,
and the expression of the update it returns; the authoring decides how the function is declared.
"""

from ....export import js_computed, js_literal as literal, js_operation, name
from ....tools import definition_type, tool_name

SCHEMAS = {"int": "z.number().int()", "bool": "z.boolean()", "str": "z.string()"}


class Atoms:
    def __init__(self, case, analysis, option):
        self.case, self.analysis, self.contracts, self.option = case, analysis, analysis.node_contracts, option
        self.tools: list[str] = []  # Tools, before the nodes that use them.

    def waiting(self, node) -> list[str]:
        """Under a perturbed schedule, the wait before an atom runs."""
        perturbed = self.option["langgraphjs.schedule"] == "perturbed"
        return [f'await sleep(wait("{node.uid}", state));'] if perturbed else []

    def atom(self, node) -> tuple[list[str], str]:
        """An atom's statements and the expression of its update."""
        p, uid = node.params, node.uid
        if (shared := js_computed(node)) is not None:
            return shared
        if node.op == "request":
            return [], f'{{ {p["dst"]}: interrupt({{ request: "{uid}" }}) }}'
        if node.op == "invoke":
            return self.invoke(node)
        if node.op == "model":
            return self.model(node)
        if node.op == "put":
            return ([f'await config.store.put(["{p["namespace"]}"], "{p["key"]}", {{ value: state.{p["src"]} }});'],
                    "{}")
        if node.op == "get":
            return ([f'const item = await config.store.get(["{p["namespace"]}"], "{p["key"]}");'],
                    f'{{ {p["dst"]}: item ? item.value.value : {literal(p["default"])} }}')
        space = literal(uid.split("."))  # A store's private cell.
        return ([f'await config.store.put({space}, "value", {{ value: state.{p["src"]} }});'],
                f'{{ {p["dst"]}: (await config.store.get({space}, "value")).value.value }}')

    def tool(self, definition, constant: str, called: str) -> str:
        """A tool of the application, declared with its typed parameters and their defaults; returns its name in
        the application."""
        params, _ = definition_type(definition)
        schema = ", ".join(f"{key}: {SCHEMAS[dtype.value]}" + (
            f".default({literal(definition['defaults'][key])})" if key in definition["defaults"] else "")
            for key, dtype in params.items())
        self.tools += [f"const {constant} = tool(({{ {', '.join(params)} }}) => {js_operation(definition)}, {{",
                       f'  name: "{called}", description: "Generated deterministic tool.", '
                       f"schema: z.object({{ {schema} }}),",
                       "});", ""]
        return constant

    def invoke(self, node) -> tuple[list[str], str]:
        call = node.params["call"]
        constant = self.tool(call["tool"], tool_name(node.uid), tool_name(node.uid))
        bound = ", ".join(f"{key}: " + (f'state.{value["var"]}' if isinstance(value, dict) else literal(value))
                          for key, value in call["args"].items())
        return [], f'{{ {call["dst"]}: await {constant}.invoke({{ {bound} }}, config) }}'

    def model(self, node) -> tuple[list[str], str]:
        """One run of the agent loop on the model's next script, which the run consumes once it gives its answer:
        the documented graph of a model node and a ToolNode, or the prebuilt ReAct agent."""
        agent, uid, option = node.params["agent"], node.uid, self.option
        returns = ", ".join(f'{tool["name"]}: "{definition_type(tool["definition"])[1].value}"'
                            for tool in agent["tools"])
        tools = ", ".join(self.tool(tool["definition"], f'{name(node)}_{tool["name"]}', tool["name"])
                          for tool in agent["tools"])
        scripted = "Streaming" if option["langgraphjs.model_stream"] else "Scripted"
        prompt = ", ".join(f"{field}: state.{field}" for field in sorted(agent["prompt"]))
        node_of_tools = f'new InterceptingToolNode([{tools}], "{agent["interceptor"]}", returns)'
        loop = (f"createReactAgent({{ llm: model, tools: {node_of_tools} }})" if option["langgraphjs.agent"] == "react"
                else f"agentGraph(model, {node_of_tools})")
        return ([f'const script = REPLIES["{uid}"][(seen["{uid}"] ?? 0) % REPLIES["{uid}"].length];',
                 f"const returns = {{ {returns} }};", f"const model = new {scripted}(script, returns);",
                 f"const agent = {loop};",
                 f"const prompt = new HumanMessage(pyjson({{ {prompt} }}));",
                 "const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;",
                 f'seen["{uid}"] = (seen["{uid}"] ?? 0) + 1;'],
                f'{{ {agent["dst"]}: typeof answer === "string" ? answer : '
                'answer.map((block) => block.text).join("") }')
