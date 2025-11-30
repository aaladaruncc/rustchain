//! # RustChain
//!
//! A lightweight, flexible agent framework for building LLM-powered applications in Rust.
//!
//! RustChain provides the core building blocks for creating ReAct (Reasoning + Acting) agents
//! that can use tools to accomplish complex tasks.
//!
//! ## Features
//!
//! - **Flexible Agent**: A ReAct agent that can use any tools you define
//! - **Tool Trait**: Simple trait for creating custom tools
//! - **LLM Abstraction**: Pluggable LLM backends (OpenAI included)
//! - **Context System**: Inject dynamic context into agent prompts
//! - **Memory Management**: Conversation history with optional clearing
//!
//! ## Quick Start
//!
//! ```rust,ignore
//! use rustchain::{Agent, OpenAIClient, Tool};
//! use async_trait::async_trait;
//! use serde_json::{json, Value};
//! use std::sync::Arc;
//!
//! // Define a custom tool
//! #[derive(Debug)]
//! struct Calculator;
//!
//! #[async_trait]
//! impl Tool for Calculator {
//!     fn name(&self) -> &str { "calculator" }
//!     fn description(&self) -> &str { "Performs basic math. Input: {\"expression\": \"2 + 2\"}" }
//!
//!     async fn call(&self, input: Value) -> Result<Value, anyhow::Error> {
//!         Ok(json!({"result": 4}))
//!     }
//! }
//!
//! #[tokio::main]
//! async fn main() -> Result<(), anyhow::Error> {
//!     let llm = Arc::new(OpenAIClient::from_env()?);
//!
//!     let mut agent = Agent::new(
//!         "MathBot",
//!         "You are a helpful math assistant.",
//!         llm
//!     )
//!     .with_max_iterations(10)
//!     .with_verbose(true);
//!
//!     agent.register_tool(Calculator);
//!
//!     let answer = agent.run("What is 2 + 2?").await?;
//!     println!("Answer: {}", answer);
//!
//!     Ok(())
//! }
//! ```
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────┐
//! │                        Agent                            │
//! │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐ │
//! │  │   System    │  │   Memory    │  │     Tools       │ │
//! │  │   Prompt    │  │ (Messages)  │  │  HashMap<Tool>  │ │
//! │  └─────────────┘  └─────────────┘  └─────────────────┘ │
//! │         │                │                  │          │
//! │         └────────────────┼──────────────────┘          │
//! │                          ▼                             │
//! │                    ┌─────────────┐                     │
//! │                    │     LLM     │                     │
//! │                    │  (OpenAI)   │                     │
//! │                    └─────────────┘                     │
//! └─────────────────────────────────────────────────────────┘
//! ```

// Core modules
pub mod agent;
pub mod llm;
pub mod tool;
pub mod openai;

// Re-export core types for convenience
pub use agent::{Agent, AgentConfig};
pub use llm::{LLM, Message, Role};
pub use tool::Tool;
pub use openai::OpenAIClient;

// Re-export common dependencies that users will need
pub use async_trait::async_trait;
pub use serde_json::{self, json, Value};
pub use anyhow;
