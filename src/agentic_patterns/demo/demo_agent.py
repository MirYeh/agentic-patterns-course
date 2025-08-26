import json
import inspect
from colorama import Fore
from dotenv import load_dotenv
from groq import Groq

from agentic_patterns.tool_pattern import weather
from agentic_patterns.tool_pattern import calculator
from agentic_patterns.tool_pattern.tool import Tool, tool

load_dotenv()

# System prompt for generating a solid plan
PLANNING_SYSTEM_PROMPT_TEMPLATE = """
You are a planning assistant. Your task is to break down the user's request into a clear, step-by-step plan.

Available tools:
{available_tools}

Create a detailed plan that:
1. Identifies what the user is asking for
2. Determines what information or calculations are needed
3. Specifies which tools (if any) need to be called and with what parameters
4. Outlines the sequence of steps to complete the request

Format your response as a structured plan with numbered steps. Be specific about tool calls needed.
If the request is simple and can be answered immediately without tools, state that clearly.

Example format:
PLAN:
1. [Step description]
2. [Tool call needed: tool_name with parameters]
3. [Next step based on tool result]
4. [Final response preparation]
"""

# Base prompts from reflection pattern
BASE_GENERATION_SYSTEM_PROMPT = """
Your task is to Generate the best content possible for the user's request.
If the user provides critique, respond with a revised version of your previous attempt.
You must always output the revised content.
"""

BASE_REFLECTION_SYSTEM_PROMPT = """
You are tasked with generating critique and recommendations to the user's generated content.
If the user content has something wrong or something to be improved, output a list of recommendations
and critiques. When the user content is ok and there's nothing to change, output this: <OK>. Do not include the
<OK> tag in your response otherwise.
"""

# System prompt for plan reflection
PLAN_REFLECTION_SYSTEM_PROMPT = """
You are a plan reviewer. Evaluate the given plan against the original user request.

Check if the plan:
1. Fully addresses the user's request
2. Uses appropriate tools for the task
3. Has logical step sequencing
4. Is complete and actionable

Response guidelines:
- If the plan is good and requires tool calls or complex processing, respond with: <OK>
- If the plan needs improvement, provide specific recommendations for improvement
- If the request is very simple (like greetings, basic questions) and can be answered immediately without any tools or complex processing, respond with: <SIMPLE>

Note: Requests that need weather information or calculations should NOT be marked as <SIMPLE> - they require tool execution.
"""

# System prompt for execution decisions
EXECUTION_SYSTEM_PROMPT = """
You are an execution coordinator. Based on the current plan and execution state, determine the next action.

Your response should be EXACTLY one of:
- TOOL_CALL: [tool_name] {"parameter": "value"} - if a tool needs to be called
- MODEL_CALL: [question_or_task] - if the model needs to process information  
- COMPLETE - if the plan is finished and ready for final response

Rules:
- If all required tools have been called and information gathered, respond with COMPLETE
- Only call tools that exist: get_weather, calculate
- Use proper JSON format for tool parameters
- Don't try to parse or process tool results - just determine next action
"""


class DemoAgent:
    """
    A demonstration agent that combines planning (ReAct-style), tool execution, and reflection patterns.
    
    This agent follows a three-phase approach:
    1. Planning: Uses ReAct-style reasoning to plan the approach
    2. Tool Execution: Uses Groq's native tool interface to execute required tools
    3. Reflection: Uses reflection to validate and improve the response
    
    Tools can be added using the @tool decorator and add_tool_from_decorator() method,
    which automatically converts function signatures to Groq's format.
    
    Attributes:
        model (str): The model name used for generating responses.
        client (Groq): An instance of the Groq client to interact with the language model.
        tool_registry (dict): Mapping of tool names to their executable functions.
        tools (list): List of tools in Groq's native format.
    """

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        self.client = Groq()
        self.model = model
        
        # Initialize empty tool registry and tools list
        self.tool_registry = {}
        self.tools = []
        
        # Add the default weather tool using add_tool method
        self._setup_default_tools()

    def _setup_default_tools(self):
        """
        Set up the default tools that come with the DemoAgent.
        Uses the @tool decorator infrastructure for automatic conversion.
        """
        # Add default tools using the automatic conversion from @tool decorator
        self.add_tool_from_decorator(weather.get_weather)
        self.add_tool_from_decorator(calculator.calculate)

    def _log_messages(self, messages: list, title: str = "MESSAGES"):
        """
        Log all messages being sent to the model in a readable format.
        
        Args:
            messages (list): List of messages to log
            title (str): Title for the message log section
        """
        print(Fore.YELLOW + f"\n📨 {title}:")
        print(Fore.YELLOW + "-" * 50)
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            print(Fore.CYAN + f"{role.upper()} PROMPT: " + Fore.YELLOW + f"{content}")
        print(Fore.YELLOW + "-" * 50)

    def _convert_tool_to_groq_format(self, tool: Tool) -> dict:
        """
        Convert a Tool object to Groq's native tool format.
        
        Args:
            tool (Tool): The Tool object to convert
            
        Returns:
            dict: Groq-compatible tool definition
        """
        # Parse the tool's function signature
        fn_signature = json.loads(tool.fn_signature)
        
        # Convert to Groq format
        groq_tool = {
            "type": "function",
            "function": {
                "name": fn_signature["name"],
                "description": fn_signature["description"],
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }
        
        # Convert parameters and determine required ones by inspecting function signature
        if "parameters" in fn_signature and "properties" in fn_signature["parameters"]:
            properties = fn_signature["parameters"]["properties"]
            
            # Inspect the actual function to determine which parameters have defaults
            sig = inspect.signature(tool.fn)
            required_params = []
            
            # Type mapping from Python types to JSON Schema types
            type_mapping = {
                "str": "string",
                "int": "integer", 
                "float": "number",
                "bool": "boolean",
                "list": "array",
                "dict": "object"
            }
            
            for param_name, param_info in properties.items():
                python_type = param_info["type"]
                json_schema_type = type_mapping.get(python_type, "string")  # Default to string
                
                groq_tool["function"]["parameters"]["properties"][param_name] = {
                    "type": json_schema_type,
                    "description": fn_signature.get("description", f"Parameter: {param_name}")
                }
                
                # Check if parameter has a default value
                if param_name in sig.parameters:
                    param = sig.parameters[param_name]
                    if param.default == inspect.Parameter.empty:
                        required_params.append(param_name)
            
            groq_tool["function"]["parameters"]["required"] = required_params
        
        return groq_tool

    def add_tool_from_decorator(self, tool: Tool):
        """
        Add a tool that was created using the @tool decorator.
        Automatically converts the Tool object to Groq format.
        
        Args:
            tool (Tool): Tool object created with @tool decorator
        """
        groq_definition = self._convert_tool_to_groq_format(tool)
        self.tool_registry[tool.name] = tool.fn
        self.tools.append(groq_definition)
        print(Fore.CYAN + f"✅ Added tool from decorator: {tool.name}")

    def list_available_tools(self) -> list:
        """
        List all available tools in the registry.
        
        Returns:
            list: List of available tool names
        """
        return list(self.tool_registry.keys())

    def _get_tools_description(self) -> str:
        """
        Generate a formatted description of all available tools for use in prompts.
        
        Returns:
            str: Formatted string describing all available tools
        """
        if not self.tools:
            return "No tools available."
        
        descriptions = []
        for tool in self.tools:
            tool_info = tool["function"]
            name = tool_info["name"]
            description = tool_info["description"].strip()
            # Take first line of description for brevity
            short_desc = description.split('\n')[0] if description else "No description available"
            descriptions.append(f"- {name}: {short_desc}")
        
        return "\n".join(descriptions)

    def _validate_tool_call(self, function_name: str, arguments: dict) -> tuple[bool, str]:
        """
        Validate that a tool call is valid before execution.
        
        Args:
            function_name (str): Name of the function to call
            arguments (dict): Arguments to pass to the function
            
        Returns:
            tuple: (is_valid, error_message)
        """
        # Check if function exists in registry
        if function_name not in self.tool_registry:
            return False, f"Function '{function_name}' not found in tool registry"
        
        # Check if function exists in Groq tools definition
        tool_found = False
        tool_params = None
        for tool in self.tools:
            if tool["function"]["name"] == function_name:
                tool_found = True
                tool_params = tool["function"]["parameters"]
                break
        
        if not tool_found:
            return False, f"Function '{function_name}' not found in tools definition"
        
        # Validate required parameters
        required_params = tool_params.get("required", [])
        for param in required_params:
            if param not in arguments:
                return False, f"Missing required parameter: '{param}'"
        
        # Validate parameter types (basic validation)
        properties = tool_params.get("properties", {})
        for arg_name, arg_value in arguments.items():
            if arg_name in properties:
                expected_type = properties[arg_name].get("type")
                if expected_type == "string" and not isinstance(arg_value, str):
                    return False, f"Parameter '{arg_name}' should be string, got {type(arg_value).__name__}"
                elif expected_type == "number" and not isinstance(arg_value, (int, float)):
                    return False, f"Parameter '{arg_name}' should be number, got {type(arg_value).__name__}"
        
        return True, ""

    def _execute_single_tool(self, function_name: str, arguments: dict, tool_call_id: str, verbose: int = 0) -> dict:
        """
        Execute a single tool call with validation.
        
        Args:
            function_name (str): Name of the function to call
            arguments (dict): Arguments to pass to the function
            tool_call_id (str): ID of the tool call
            verbose (int): Verbosity level
            
        Returns:
            dict: Result of the tool execution
        """
        print(Fore.GREEN + f"\nExecuting Tool: {function_name}")
        print(Fore.GREEN + f"Arguments: {arguments}")
        
        # Validate the tool call
        is_valid, error_msg = self._validate_tool_call(function_name, arguments)
        if not is_valid:
            error_result = {"error": error_msg}
            print(Fore.RED + f"❌ Validation Error: {error_msg}")
            return error_result
        
        try:
            # Get the function from registry and execute it
            func = self.tool_registry[function_name]
            result = func(**arguments)
            
            if verbose > 0:
                print(Fore.GREEN + f"✅ Tool Result: {result}")
            
            return {"success": True, "result": result}
            
        except Exception as e:
            error_result = {"error": f"Tool execution failed: {str(e)}"}
            print(Fore.RED + f"❌ Execution Error: {str(e)}")
            return error_result

    def _request_completion(
        self,
        messages: list,
        use_tools: bool = False,
        verbose: int = 0,
        log_title: str = "COMPLETION",
        log_color: str = "",
    ):
        """
        Request a completion from the Groq model, optionally with tools.
        
        Args:
            messages (list): List of messages for the conversation
            use_tools (bool): Whether to include tools in the request
            verbose (int): Verbosity level for logging
            log_title (str): Title for logging output
            log_color (str): Color for logging output
            
        Returns:
            The completion response from Groq
        """
        # Always log messages being sent to the model
        self._log_messages(messages, f"{log_title} MESSAGES")
        
        if use_tools:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto"
            )
        else:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages
            )
        
        if verbose > 0:
            print(log_color, f"{log_title}\n", response.choices[0].message.content or "Tool calls requested")
        
        return response

    def _generate_plan(self, user_msg: str, verbose: int = 0) -> str:
        """
        Step 1: Generate a solid plan for the user's request.
        
        Args:
            user_msg (str): The user's input message
            verbose (int): Verbosity level for logging
            
        Returns:
            str: The generated plan
        """
        print(Fore.CYAN + "\n=== STEP 1: PLAN GENERATION ===")
        
        # Generate dynamic planning prompt with current tools
        tools_description = self._get_tools_description()
        planning_prompt = PLANNING_SYSTEM_PROMPT_TEMPLATE.format(available_tools=tools_description)
        
        planning_messages = [
            {"role": "system", "content": planning_prompt},
            {"role": "user", "content": f"Create a plan for: {user_msg}"}
        ]
        
        planning_response = self._request_completion(
            planning_messages, 
            use_tools=False, 
            verbose=verbose,
            log_title="PLAN GENERATION",
            log_color=Fore.CYAN
        )
        
        return planning_response.choices[0].message.content

    def _reflect_on_plan(self, user_msg: str, plan: str, verbose: int = 0, max_iterations: int = 2) -> tuple:
        """
        Step 2: Reflect on the plan and improve it if needed.
        
        Args:
            user_msg (str): Original user message
            plan (str): Generated plan
            verbose (int): Verbosity level for logging
            max_iterations (int): Maximum plan improvement iterations
            
        Returns:
            tuple: (final_plan, is_simple_request)
        """
        print(Fore.MAGENTA + "\n=== STEP 2: PLAN REFLECTION ===")
        
        current_plan = plan
        
        for iteration in range(max_iterations):
            print(Fore.MAGENTA + f"\nPlan Reflection Iteration {iteration + 1}/{max_iterations}")
            
            reflection_messages = [
                {"role": "system", "content": PLAN_REFLECTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Original request: {user_msg}\n\nPlan to evaluate:\n{current_plan}"}
            ]
            
            reflection_response = self._request_completion(
                reflection_messages,
                use_tools=False,
                verbose=verbose,
                log_title=f"PLAN REFLECTION {iteration + 1}",
                log_color=Fore.MAGENTA
            )
            
            reflection_content = reflection_response.choices[0].message.content
            
            if "<OK>" in reflection_content:
                print(Fore.MAGENTA + "✅ Plan approved!")
                return current_plan, False
            elif "<SIMPLE>" in reflection_content:
                print(Fore.MAGENTA + "✅ Simple request - no complex plan needed!")
                return current_plan, True
            else:
                print(Fore.MAGENTA + f"🔄 Plan needs improvement: {reflection_content}")
                
                # Generate improved plan
                improvement_messages = [
                    {"role": "system", "content": PLANNING_SYSTEM_PROMPT_TEMPLATE.format(available_tools=self._get_tools_description())},
                    {"role": "user", "content": f"Original request: {user_msg}\n\nPrevious plan:\n{current_plan}\n\nImprovement needed:\n{reflection_content}\n\nCreate an improved plan:"}
                ]
                
                improved_response = self._request_completion(
                    improvement_messages,
                    use_tools=False,
                    verbose=verbose,
                    log_title=f"PLAN IMPROVEMENT {iteration + 1}",
                    log_color=Fore.MAGENTA
                )
                
                current_plan = improved_response.choices[0].message.content
        
        print(Fore.MAGENTA + "⚠️ Max plan iterations reached, proceeding with current plan")
        return current_plan, False

    def _execute_plan(self, user_msg: str, plan: str, verbose: int = 0, max_iterations: int = 3) -> str:
        """
        Step 3: Execute the plan iteratively, calling tools or model as needed.
        
        Args:
            user_msg (str): Original user message
            plan (str): The approved plan
            verbose (int): Verbosity level for logging
            max_iterations (int): Maximum execution iterations
            
        Returns:
            str: Execution results and context for final response
        """
        print(Fore.GREEN + "\n=== STEP 3: PLAN EXECUTION ===")
        
        execution_context = f"Original request: {user_msg}\nPlan: {plan}\n\nExecution log:\n"
        
        for iteration in range(max_iterations):
            print(Fore.GREEN + f"\nExecution Iteration {iteration + 1}/{max_iterations}")
            
            # Determine next action
            decision_messages = [
                {"role": "system", "content": EXECUTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"{execution_context}\n\nWhat is the next action needed?"}
            ]
            
            decision_response = self._request_completion(
                decision_messages,
                use_tools=False,
                verbose=verbose,
                log_title=f"EXECUTION DECISION {iteration + 1}",
                log_color=Fore.GREEN
            )
            
            decision = decision_response.choices[0].message.content.strip()
            print(Fore.GREEN + f"Decision: {decision}")
            
            if decision.startswith("COMPLETE"):
                print(Fore.GREEN + "✅ Plan execution complete!")
                break
            elif decision.startswith("TOOL_CALL:"):
                # Parse tool call
                parts = decision.split(":", 1)[1].strip().split(" ", 1)
                tool_name = parts[0]
                
                try:
                    tool_params = json.loads(parts[1]) if len(parts) > 1 else {}
                    print(Fore.GREEN + f"🔧 Calling tool: {tool_name} with {tool_params}")
                    
                    # Execute tool
                    result = self._execute_single_tool(tool_name, tool_params, f"exec_{iteration}", verbose)
                    execution_context += f"- Called {tool_name}({tool_params}) -> {result}\n"
                    
                except (json.JSONDecodeError, IndexError) as e:
                    error_msg = f"Failed to parse tool call: {e}"
                    print(Fore.RED + f"❌ {error_msg}")
                    execution_context += f"- Error: {error_msg}\n"
                    
            elif decision.startswith("MODEL_CALL:"):
                # Parse model call
                task = decision.split(":", 1)[1].strip()
                print(Fore.GREEN + f"🤖 Model processing: {task}")
                
                model_messages = [
                    {"role": "user", "content": f"Context: {execution_context}\n\nTask: {task}"}
                ]
                
                model_response = self._request_completion(
                    model_messages,
                    use_tools=False,
                    verbose=verbose,
                    log_title=f"MODEL CALL {iteration + 1}",
                    log_color=Fore.GREEN
                )
                
                model_result = model_response.choices[0].message.content
                execution_context += f"- Model processed '{task}' -> {model_result}\n"
            else:
                print(Fore.RED + f"❌ Unknown decision format: {decision}")
                execution_context += f"- Error: Unknown decision format\n"
        
        if iteration == max_iterations - 1:
            print(Fore.GREEN + "⚠️ Max execution iterations reached")
            
        return execution_context

    def _generate_final_response(self, user_msg: str, execution_context: str, verbose: int = 0) -> str:
        """
        Step 4: Generate final natural language response to the user.
        
        Args:
            user_msg (str): Original user message
            execution_context (str): Context from plan execution
            verbose (int): Verbosity level for logging
            
        Returns:
            str: Final natural language response
        """
        print(Fore.YELLOW + "\n=== STEP 4: FINAL RESPONSE GENERATION ===")
        
        response_messages = [
            {"role": "system", "content": "You are a helpful assistant. Based on the execution context, provide a clear, natural language response to the user's original request. Be concise but complete."},
            {"role": "user", "content": f"Original request: {user_msg}\n\nExecution context:\n{execution_context}\n\nProvide a natural language response:"}
        ]
        
        response = self._request_completion(
            response_messages,
            use_tools=False,
            verbose=verbose,
            log_title="FINAL RESPONSE",
            log_color=Fore.YELLOW
        )
        
        return response.choices[0].message.content

    def _execute_tools(self, tool_response, verbose: int = 0) -> dict:
        """
        Tool execution phase: Execute any tool calls identified in the planning phase.
        Automatically handles all registered tools with validation.
        
        Args:
            tool_response: The response containing potential tool calls
            verbose (int): Verbosity level for logging
            
        Returns:
            dict: Results from tool execution
        """
        print(Fore.GREEN + "\n=== TOOL EXECUTION PHASE ===")
        
        tool_results = {}
        message = tool_response.choices[0].message
        
        if message.tool_calls:
            print(Fore.GREEN + f"Found {len(message.tool_calls)} tool call(s) to execute")
            
            for tool_call in message.tool_calls:
                function_name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError as e:
                    error_result = {"error": f"Invalid JSON in tool arguments: {str(e)}"}
                    tool_results[tool_call.id] = error_result
                    print(Fore.RED + f"❌ JSON Parse Error for {function_name}: {str(e)}")
                    continue
                
                # Execute the tool using the smart execution system
                result = self._execute_single_tool(
                    function_name, 
                    arguments, 
                    tool_call.id, 
                    verbose
                )
                tool_results[tool_call.id] = result
        else:
            print(Fore.GREEN + "No tool calls needed for this request.")
            
        return tool_results

    def _reflect_on_response(
        self, 
        user_msg: str, 
        planning_content: str, 
        tool_results: dict, 
        verbose: int = 0,
        n_steps: int = 3
    ) -> str:
        """
        Reflection phase: Generate response and use reflection to improve it.
        
        Args:
            user_msg (str): Original user message
            planning_content (str): Content from planning phase
            tool_results (dict): Results from tool execution
            verbose (int): Verbosity level for logging
            n_steps (int): Maximum number of reflection steps
            
        Returns:
            str: Final refined response
        """
        print(Fore.MAGENTA + "\n=== REFLECTION PHASE ===")
        
        # Prepare context for generation
        context = f"User request: {user_msg}\n"
        context += f"Planning thoughts: {planning_content}\n"
        
        if tool_results:
            context += f"Tool results: {json.dumps(tool_results, indent=2)}\n"
        
        context += "Please provide a comprehensive response to the user's request based on the above information."
        
        # Generation history for reflection pattern
        generation_messages = [
            {"role": "system", "content": BASE_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": context}
        ]
        
        # Reflection history
        reflection_messages = [
            {"role": "system", "content": BASE_REFLECTION_SYSTEM_PROMPT},
            {"role": "user", "content": f"Original request: {user_msg}"}
        ]
        
        current_response = None
        
        for step in range(n_steps):
            print(Fore.MAGENTA + f"\nReflection Step {step + 1}/{n_steps}")
            
            # Generate response
            generation_response = self._request_completion(
                generation_messages,
                use_tools=False,
                verbose=verbose,
                log_title=f"GENERATION {step + 1}",
                log_color=Fore.BLUE
            )
            
            current_response = generation_response.choices[0].message.content
            
            # Add generation to reflection context
            reflection_messages.append({"role": "user", "content": current_response})
            
            # Get reflection/critique
            critique_response = self._request_completion(
                reflection_messages,
                use_tools=False,
                verbose=verbose,
                log_title=f"REFLECTION {step + 1}",
                log_color=Fore.MAGENTA
            )
            
            critique = critique_response.choices[0].message.content
            
            # Check if reflection is satisfied
            if "<OK>" in critique:
                print(Fore.MAGENTA + "Reflection satisfied. Final response ready.")
                break
                
            # Add critique to generation context for next iteration
            generation_messages.append({"role": "assistant", "content": current_response})
            generation_messages.append({"role": "user", "content": critique})
            reflection_messages.append({"role": "assistant", "content": critique})
        
        return current_response

    def run(
        self,
        user_msg: str,
        verbose: int = 1
    ) -> str:
        """
        Main execution method implementing the systematic 4-step flow:
        1. Generate a solid plan
        2. Reflect on the plan (with up to 2 iterations)
        3. Execute the plan iteratively (up to 3 iterations)
        4. Generate final natural language response
        
        Args:
            user_msg (str): The user's input message
            verbose (int): Verbosity level for logging
            
        Returns:
            str: Final natural language response
        """
        print(Fore.YELLOW + f"\n🤖 DemoAgent Processing: {user_msg}")
        print(Fore.YELLOW + "=" * 80)
        
        try:
            # Step 1: Generate Plan
            plan = self._generate_plan(user_msg, verbose)
            
            # Step 2: Reflect on Plan
            final_plan, is_simple = self._reflect_on_plan(user_msg, plan, verbose, max_iterations=2)
            
            # Step 2.2: Handle simple requests immediately
            if is_simple:
                print(Fore.YELLOW + "\n=== SIMPLE REQUEST - GENERATING DIRECT RESPONSE ===")
                simple_response_messages = [
                    {"role": "system", "content": "You are a helpful assistant. Provide a direct, natural response to the user's simple request."},
                    {"role": "user", "content": user_msg}
                ]
                
                simple_response = self._request_completion(
                    simple_response_messages,
                    use_tools=False,
                    verbose=verbose,
                    log_title="SIMPLE RESPONSE",
                    log_color=Fore.YELLOW
                )
                
                final_response = simple_response.choices[0].message.content
            else:
                # Step 3: Execute Plan
                execution_context = self._execute_plan(user_msg, final_plan, verbose, max_iterations=3)
                
                # Step 4: Generate Final Response
                final_response = self._generate_final_response(user_msg, execution_context, verbose)
            
            print(Fore.YELLOW + "\n" + "=" * 80)
            print(Fore.YELLOW + "🎯 FINAL RESPONSE:")
            print(Fore.RESET + final_response)
            
            return final_response
            
        except Exception as e:
            error_msg = f"Error during processing: {str(e)}"
            print(Fore.RED + f"❌ {error_msg}")
            return f"I apologize, but I encountered an error while processing your request: {error_msg}"


if __name__ == "__main__":
    agent = DemoAgent()
    
    print(f"🔧 Default tools loaded: {agent.list_available_tools()}")
    
    # Test with various queries to demonstrate the new systematic flow
    test_queries = [
        "Hello, how are you?",  # Simple request
        "What is 25 * 4?",  # Calculator tool needed
        "What's the weather like in Madrid?",  # Weather tool needed
        "Calculate 15 + 27 and tell me if that temperature in Celsius would be comfortable in Barcelona"  # Complex multi-step
    ]
    
    for query in test_queries:
        print(Fore.CYAN + f"\n{'='*100}")
        print(Fore.CYAN + f"Testing Query: {query}")
        print(Fore.CYAN + f"{'='*100}")
        
        response = agent.run(query, verbose=1)
        
        print(Fore.GREEN + f"\n✅ Completed processing: {query}")
        print(Fore.RESET + "-" * 100)
