//! Agent module - the core ReAct agent implementation
//! 
//! This module provides a flexible agent that can use tools to accomplish tasks.

use crate::llm::{Message, Role, LLM};
use crate::tool::Tool;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

/// Configuration for the agent's behavior
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Maximum number of reasoning iterations before giving up
    pub max_iterations: usize,
    /// Whether to print verbose output during execution
    pub verbose: bool,
    /// Whether to clear memory between runs
    pub clear_memory_on_run: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            verbose: true,
            clear_memory_on_run: false,
        }
    }
}

/// A ReAct (Reasoning + Acting) agent that can use tools to accomplish tasks.
/// 
/// # Example
/// 
/// ```rust,ignore
/// use rustchain::{Agent, OpenAIClient};
/// use std::sync::Arc;
/// 
/// let llm = Arc::new(OpenAIClient::from_env()?);
/// let mut agent = Agent::new("MyAgent", "You are a helpful assistant.", llm);
/// 
/// // Register tools
/// agent.register_tool(MyTool::new());
/// 
/// // Run the agent
/// let response = agent.run("What is 2 + 2?").await?;
/// ```
pub struct Agent {
    /// The name of this agent
    pub name: String,
    /// The system prompt that defines the agent's behavior
    pub system_prompt: String,
    /// Registered tools the agent can use
    pub tools: HashMap<String, Arc<dyn Tool>>,
    /// The LLM backend
    pub llm: Arc<dyn LLM>,
    /// Conversation memory
    pub memory: Vec<Message>,
    /// Agent configuration
    pub config: AgentConfig,
    /// Custom context that gets injected into the system prompt
    /// Use this for user-specific data, session info, etc.
    pub context: HashMap<String, String>,
}

impl Agent {
    /// Create a new agent with the given name, system prompt, and LLM.
    pub fn new(name: impl Into<String>, system_prompt: impl Into<String>, llm: Arc<dyn LLM>) -> Self {
        Self {
            name: name.into(),
            system_prompt: system_prompt.into(),
            tools: HashMap::new(),
            llm,
            memory: Vec::new(),
            config: AgentConfig::default(),
            context: HashMap::new(),
        }
    }

    /// Set the maximum number of iterations
    pub fn with_max_iterations(mut self, max: usize) -> Self {
        self.config.max_iterations = max;
        self
    }

    /// Set verbose mode
    pub fn with_verbose(mut self, verbose: bool) -> Self {
        self.config.verbose = verbose;
        self
    }

    /// Set whether to clear memory on each run
    pub fn with_clear_memory_on_run(mut self, clear: bool) -> Self {
        self.config.clear_memory_on_run = clear;
        self
    }

    /// Add a context value that will be injected into the system prompt
    pub fn with_context(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.context.insert(key.into(), value.into());
        self
    }

    /// Set a context value (mutable version)
    pub fn set_context(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.context.insert(key.into(), value.into());
    }

    /// Remove a context value
    pub fn remove_context(&mut self, key: &str) -> Option<String> {
        self.context.remove(key)
    }

    /// Get a context value
    pub fn get_context(&self, key: &str) -> Option<&String> {
        self.context.get(key)
    }

    /// Clear all context
    pub fn clear_context(&mut self) {
        self.context.clear();
    }

    /// Clear conversation memory
    pub fn clear_memory(&mut self) {
        self.memory.clear();
    }

    /// Register a tool for the agent to use
    pub fn register_tool(&mut self, tool: impl Tool + 'static) {
        self.tools.insert(tool.name().to_string(), Arc::new(tool));
    }

    /// Build the complete system prompt including tools and context
    fn build_system_prompt(&self) -> String {
        let mut prompt = self.system_prompt.clone();
        
        // Add custom context if available
        if !self.context.is_empty() {
            prompt.push_str("\n\n**CONTEXT:**\n");
            for (key, value) in &self.context {
                prompt.push_str(&format!("- {}: {}\n", key, value));
            }
        }
        
        // Add tool descriptions
        if !self.tools.is_empty() {
            prompt.push_str("\n\n**AVAILABLE TOOLS:**\n\n");
            for tool in self.tools.values() {
                prompt.push_str(&format!("- `{}`: {}\n", tool.name(), tool.description()));
            }
        }
        
        // Add ReAct format instructions
        prompt.push_str("\n\n**RESPONSE FORMAT:**\n\n");
        prompt.push_str("To use a tool, respond with:\n");
        prompt.push_str("```\n");
        prompt.push_str("Thought: [your reasoning about what to do]\n");
        prompt.push_str("Action: [tool_name]\n");
        prompt.push_str("Action Input: [JSON input for the tool]\n");
        prompt.push_str("```\n\n");
        prompt.push_str("After receiving an observation, continue reasoning or provide the final answer.\n\n");
        prompt.push_str("When you have the final answer, respond with:\n");
        prompt.push_str("```\n");
        prompt.push_str("Thought: [your final reasoning]\n");
        prompt.push_str("Final Answer: [your response to the user]\n");
        prompt.push_str("```\n");
        
        prompt
    }

    /// Parse the LLM response into an action
    fn parse_response(&self, response: &str) -> AgentAction {
        let lines: Vec<&str> = response.lines().collect();
        let mut thought = String::new();
        let mut action = None;
        let mut action_input = String::new();
        let mut final_answer: Option<String> = None;
        let mut capturing_input = false;
        let mut capturing_final_answer = false;

        for line in lines {
            let trimmed = line.trim();
            
            if let Some(t) = trimmed.strip_prefix("Thought:") {
                thought = t.trim().to_string();
                capturing_input = false;
                capturing_final_answer = false;
            } else if let Some(a) = trimmed.strip_prefix("Action:") {
                action = Some(a.trim().to_string());
                capturing_input = false;
                capturing_final_answer = false;
            } else if let Some(i) = trimmed.strip_prefix("Action Input:") {
                // Strip any comments (text after #)
                let cleaned = if let Some(pos) = i.find('#') {
                    &i[..pos]
                } else {
                    i
                };
                action_input = cleaned.trim().to_string();
                capturing_input = true;
                capturing_final_answer = false;
            } else if let Some(f) = trimmed.strip_prefix("Final Answer:") {
                final_answer = Some(f.trim().to_string());
                capturing_input = false;
                capturing_final_answer = true;
            } else if capturing_final_answer {
                // Continue capturing multiline final answer
                if let Some(ref mut answer) = final_answer {
                    if !answer.is_empty() {
                        answer.push('\n');
                    }
                    answer.push_str(line); // Preserve original formatting
                }
            } else if capturing_input && !trimmed.is_empty() {
                // Continue capturing multiline JSON input, but stop at comments
                if trimmed.starts_with('#') {
                    capturing_input = false;
                } else {
                    if !action_input.is_empty() {
                        action_input.push('\n');
                    }
                    // Strip any inline comments
                    let cleaned = if let Some(pos) = trimmed.find('#') {
                        &trimmed[..pos]
                    } else {
                        trimmed
                    };
                    action_input.push_str(cleaned.trim());
                }
            }
        }

        if let Some(answer) = final_answer {
            AgentAction::Finish { thought, answer }
        } else if let Some(tool_name) = action {
            AgentAction::Act { thought, tool_name, tool_input: action_input }
        } else {
            // If no structured response, treat as final answer
            AgentAction::Finish { 
                thought: "Providing direct response".to_string(), 
                answer: response.to_string() 
            }
        }
    }

    /// Run the agent with the given input
    pub async fn run(&mut self, input: &str) -> Result<String, anyhow::Error> {
        // Optionally clear memory before running
        if self.config.clear_memory_on_run {
            self.clear_memory();
        }

        // Initialize memory with system prompt if empty
        if self.memory.is_empty() {
            let system_prompt = self.build_system_prompt();
            self.memory.push(Message::new(Role::System, &system_prompt));
        }

        // Add user input
        self.memory.push(Message::new(Role::User, input));

        // ReAct loop
        for iteration in 0..self.config.max_iterations {
            if self.config.verbose {
                println!("\n🔄 Iteration {}/{}", iteration + 1, self.config.max_iterations);
            }

            // Get LLM response
            let response = self.llm.chat_completion(&self.memory).await?;
            
            // Parse the response
            let action = self.parse_response(&response);

            match action {
                AgentAction::Act { thought, tool_name, tool_input } => {
                    if self.config.verbose {
                        println!("💭 Thought: {}", thought);
                        println!("🔧 Action: {}", tool_name);
                        println!("📝 Input: {}", tool_input);
                    }

                    // Execute the tool
                    if let Some(tool) = self.tools.get(&tool_name) {
                        let input_json: Value = serde_json::from_str(&tool_input)
                            .unwrap_or_else(|_| serde_json::json!({"input": tool_input}));
                        
                        match tool.call(input_json).await {
                            Ok(result) => {
                                let observation = format!("Observation: {}", serde_json::to_string_pretty(&result)?);
                                
                                if self.config.verbose {
                                    println!("📊 {}", observation);
                                }

                                self.memory.push(Message::new(Role::Assistant, &response));
                                self.memory.push(Message::new(Role::User, &observation));
                            }
                            Err(e) => {
                                let error_msg = format!("Observation: Error executing tool: {}", e);
                                if self.config.verbose {
                                    println!("❌ {}", error_msg);
                                }
                                self.memory.push(Message::new(Role::Assistant, &response));
                                self.memory.push(Message::new(Role::User, &error_msg));
                            }
                        }
                    } else {
                        let error_msg = format!(
                            "Observation: Tool '{}' not found. Available tools: {:?}", 
                            tool_name, 
                            self.tools.keys().collect::<Vec<_>>()
                        );
                        if self.config.verbose {
                            println!("❌ {}", error_msg);
                        }
                        self.memory.push(Message::new(Role::Assistant, &response));
                        self.memory.push(Message::new(Role::User, &error_msg));
                    }
                }
                AgentAction::Finish { thought, answer } => {
                    if self.config.verbose {
                        println!("💭 Thought: {}", thought);
                        println!("✅ Final Answer: {}", answer);
                    }

                    self.memory.push(Message::new(Role::Assistant, &response));
                    return Ok(answer);
                }
            }
        }

        Err(anyhow::anyhow!(
            "Agent exceeded maximum iterations ({}) without providing a final answer",
            self.config.max_iterations
        ))
    }

    /// Run the agent and return the full conversation history
    pub async fn run_with_history(&mut self, input: &str) -> Result<(String, Vec<Message>), anyhow::Error> {
        let answer = self.run(input).await?;
        Ok((answer, self.memory.clone()))
    }
}

/// Internal enum representing the agent's next action
enum AgentAction {
    Act {
        thought: String,
        tool_name: String,
        tool_input: String,
    },
    Finish {
        thought: String,
        answer: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_config_default() {
        let config = AgentConfig::default();
        assert_eq!(config.max_iterations, 20);
        assert!(config.verbose);
        assert!(!config.clear_memory_on_run);
    }

    #[test]
    fn test_agent_context() {
        use crate::openai::OpenAIClient;
        
        // We can't actually create an agent without a valid LLM in tests,
        // but we can test the context methods if we had a mock
    }
}
