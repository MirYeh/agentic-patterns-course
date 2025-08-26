import os
import json
import datetime
from colorama import Fore
from dotenv import load_dotenv
from groq import Groq

from agentic_patterns.tool_pattern import weather
from agentic_patterns.utils.completions import build_prompt_structure
from agentic_patterns.utils.completions import ChatHistory
from agentic_patterns.utils.completions import completions_create
from agentic_patterns.utils.completions import update_chat_history
from agentic_patterns.utils.logging import fancy_step_tracker

load_dotenv()

# ReAct-style system prompt for planning
PLANNING_SYSTEM_PROMPT = """
You operate by running a loop with the following steps: Thought, Action, Observation.
You are provided with function signatures and may call functions to assist with the user query.
Don't make assumptions about what values to plug into functions.

For planning purposes, think through what you need to do step by step.
Use the available tools when needed to gather information.

Available tools:
- get_weather: Returns current weather in a given location

Think through the user's request and determine what actions are needed.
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


class DemoAgent:
    """
    A demonstration agent that combines planning (ReAct-style), tool execution, and reflection patterns.
    
    This agent follows a three-phase approach:
    1. Planning: Uses ReAct-style reasoning to plan the approach
    2. Tool Execution: Uses Groq's native tool interface to execute required tools
    3. Reflection: Uses reflection to validate and improve the response
    
    Attributes:
        model (str): The model name used for generating responses.
        client (Groq): An instance of the Groq client to interact with the language model.
        tools (list): List of tools in Groq's native format.
    """

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        self.client = Groq()
        self.model = model
        
        # Convert weather tool to Groq's native format
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Returns the current weather in a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. Madrid, Barcelona"
                            },
                            "metric": {
                                "type": "string",
                                "description": "The metric to use for temperature",
                                "enum": ["Celsius", "Fahrenheit"],
                                "default": "Celsius"
                            }
                        },
                        "required": ["location"]
                    }
                }
            }
        ]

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
            print(Fore.YELLOW + f"{role}: {content}")
        print(Fore.YELLOW + "-" * 50)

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

    def _plan_request(self, user_msg: str, verbose: int = 0) -> tuple:
        """
        Planning phase: Use ReAct-style reasoning to understand the request and plan actions.
        
        Args:
            user_msg (str): The user's input message
            verbose (int): Verbosity level for logging
            
        Returns:
            tuple: (planning_response, tool_calls_needed)
        """
        print(Fore.CYAN + "\n=== PLANNING PHASE ===")
        
        planning_messages = [
            {"role": "system", "content": PLANNING_SYSTEM_PROMPT},
            {"role": "user", "content": f"Plan how to handle this request: {user_msg}"}
        ]
        
        # First, get a planning response without tools to understand the approach
        planning_response = self._request_completion(
            planning_messages, 
            use_tools=False, 
            verbose=verbose,
            log_title="PLANNING THOUGHT",
            log_color=Fore.CYAN
        )
        
        planning_content = planning_response.choices[0].message.content
        
        # Now check if we need to use tools for the actual request
        tool_messages = [
            {"role": "user", "content": user_msg}
        ]
        
        tool_response = self._request_completion(
            tool_messages,
            use_tools=True,
            verbose=verbose,
            log_title="TOOL PLANNING",
            log_color=Fore.CYAN
        )
        
        return planning_content, tool_response

    def _execute_tools(self, tool_response, verbose: int = 0) -> dict:
        """
        Tool execution phase: Execute any tool calls identified in the planning phase.
        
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
            for tool_call in message.tool_calls:
                function_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments)
                
                print(Fore.GREEN + f"\nExecuting Tool: {function_name}")
                print(Fore.GREEN + f"Arguments: {arguments}")
                
                if function_name == "get_weather":
                    # Use the actual weather function from the tool pattern
                    result = weather.get_weather.fn(**arguments)
                    tool_results[tool_call.id] = result
                    
                    if verbose > 0:
                        print(Fore.GREEN + f"Tool Result: {result}")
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
        verbose: int = 1,
        max_reflection_steps: int = 3
    ) -> str:
        """
        Main execution method that orchestrates all three phases.
        
        Args:
            user_msg (str): The user's input message
            verbose (int): Verbosity level for logging
            max_reflection_steps (int): Maximum steps for reflection phase
            
        Returns:
            str: Final response after all phases
        """
        print(Fore.YELLOW + f"\n🤖 DemoAgent Processing: {user_msg}")
        print(Fore.YELLOW + "=" * 60)
        
        # Phase 1: Planning
        planning_content, tool_response = self._plan_request(user_msg, verbose)
        
        # Phase 2: Tool Execution  
        tool_results = self._execute_tools(tool_response, verbose)
        
        # Phase 3: Reflection
        final_response = self._reflect_on_response(
            user_msg, 
            planning_content, 
            tool_results, 
            verbose,
            max_reflection_steps
        )
        
        print(Fore.YELLOW + "\n" + "=" * 60)
        print(Fore.YELLOW + "🎯 FINAL RESPONSE:")
        print(Fore.RESET + final_response)
        
        return final_response


if __name__ == "__main__":
    agent = DemoAgent()
    
    # Test with weather-related queries
    test_queries = [
        "What's the weather like in Tel Aviv?",
        "Should I bring an umbrella if I'm going to Madrid today?",
        "What should I wear in Barcelona based on the current weather?"
    ]
    
    for query in test_queries:
        print(Fore.CYAN + f"\n{'='*80}")
        print(Fore.CYAN + f"Testing Query: {query}")
        print(Fore.CYAN + f"{'='*80}")
        
        response = agent.run(query, verbose=1, max_reflection_steps=2)
        
        print(Fore.GREEN + f"\n✅ Completed processing: {query}")
        print(Fore.RESET + "-" * 80)
