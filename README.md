# 🦀 RustChain

A lightweight, flexible agent framework for building LLM-powered applications in Rust.

## Features

- **🤖 ReAct Agent**: Implements the Reasoning + Acting pattern for tool-using agents
- **🔧 Flexible Tools**: Simple trait-based system for creating custom tools
- **🧠 LLM Abstraction**: Pluggable LLM backends (OpenAI included out of the box)
- **📝 Context System**: Inject dynamic context into agent prompts
- **💾 Memory Management**: Conversation history with optional clearing between runs
- **⚡ Async/Await**: Built on Tokio for high-performance async execution

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
rustchain = { git = "https://github.com/aaladaruncc/rustchain" }
tokio = { version = "1.0", features = ["full"] }
```

## Quick Start

```rust
use rustchain::{Agent, OpenAIClient, Tool, async_trait, json, Value};
use std::sync::Arc;

// 1. Define a custom tool
#[derive(Debug)]
struct Calculator;

#[async_trait]
impl Tool for Calculator {
    fn name(&self) -> &str { "calculator" }
    
    fn description(&self) -> &str { 
        "Adds two numbers. Input: {\"a\": number, \"b\": number}" 
    }
    
    async fn call(&self, input: Value) -> Result<Value, rustchain::anyhow::Error> {
        let a = input["a"].as_f64().unwrap_or(0.0);
        let b = input["b"].as_f64().unwrap_or(0.0);
        Ok(json!({"result": a + b}))
    }
}

// 2. Create and run the agent
#[tokio::main]
async fn main() -> Result<(), rustchain::anyhow::Error> {
    let llm = Arc::new(OpenAIClient::from_env()?);
    
    let mut agent = Agent::new(
        "MathBot",
        "You are a helpful math assistant.",
        llm
    )
    .with_max_iterations(10)
    .with_verbose(true);
    
    agent.register_tool(Calculator);
    
    let answer = agent.run("What is 2 + 2?").await?;
    println!("Answer: {}", answer);
    
    Ok(())
}
```

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        Agent                            │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐ │
│  │   System    │  │   Memory    │  │     Tools       │ │
│  │   Prompt    │  │ (Messages)  │  │  HashMap<Tool>  │ │
│  └─────────────┘  └─────────────┘  └─────────────────┘ │
│         │                │                  │          │
│         └────────────────┼──────────────────┘          │
│                          ▼                             │
│                    ┌─────────────┐                     │
│                    │     LLM     │                     │
│                    │  (Pluggable)│                     │
│                    └─────────────┘                     │
└─────────────────────────────────────────────────────────┘
```

## Core Components

### Agent

The main orchestrator that implements the ReAct loop:

```rust
let mut agent = Agent::new("name", "system prompt", llm)
    .with_max_iterations(20)         // Max reasoning steps
    .with_verbose(true)              // Print debug output
    .with_clear_memory_on_run(true)  // Fresh context each run
    .with_context("key", "value");   // Add custom context

agent.register_tool(MyTool);
let response = agent.run("user input").await?;
```

#### Configuration Options

| Method | Description | Default |
|--------|-------------|---------|
| `with_max_iterations(n)` | Maximum reasoning steps before giving up | 20 |
| `with_verbose(bool)` | Print debug output during execution | true |
| `with_clear_memory_on_run(bool)` | Clear conversation history on each run | false |
| `with_context(key, value)` | Add key-value context to system prompt | - |

### Tool Trait

Create custom tools by implementing the `Tool` trait:

```rust
use rustchain::{Tool, async_trait, Value};

#[derive(Debug)]
struct MyTool {
    // Add any state your tool needs
    api_key: String,
}

#[async_trait]
impl Tool for MyTool {
    fn name(&self) -> &str {
        "my_tool"
    }

    fn description(&self) -> &str {
        "Description of what this tool does. \
         Explain the expected input format: {\"param\": \"value\"}"
    }

    async fn call(&self, input: Value) -> Result<Value, rustchain::anyhow::Error> {
        // Parse input
        let param = input["param"]
            .as_str()
            .ok_or_else(|| rustchain::anyhow::anyhow!("Missing 'param'"))?;
        
        // Do work...
        
        // Return result as JSON
        Ok(rustchain::json!({"result": "success", "data": param}))
    }
}
```

### LLM Trait

Use the included OpenAI client or implement your own:

```rust
// Using OpenAI (included)
let llm = OpenAIClient::from_env()?;  // Uses OPENAI_API_KEY env var
let llm = OpenAIClient::new("your-api-key".to_string());
let llm = OpenAIClient::new("key".to_string()).with_model("gpt-4");

// Or implement your own LLM backend
use rustchain::{LLM, Message, async_trait};

struct MyLLM;

#[async_trait]
impl LLM for MyLLM {
    async fn chat_completion(&self, messages: &[Message]) -> Result<String, rustchain::anyhow::Error> {
        // Your implementation here
        // messages contains the conversation history
        Ok("response".to_string())
    }
}
```

### Context System

Inject dynamic data into the agent's system prompt:

```rust
// Using builder pattern
let agent = Agent::new("Bot", "You help users.", llm)
    .with_context("user_id", "12345")
    .with_context("timezone", "America/New_York");

// Or mutably after creation
agent.set_context("session_id", "abc123");
agent.remove_context("old_key");

// Context appears in system prompt as:
// **CONTEXT:**
// - user_id: 12345
// - timezone: America/New_York
// - session_id: abc123
```

### Memory Management

Control conversation history:

```rust
// Clear memory between runs (useful for stateless queries)
let agent = Agent::new("Bot", "prompt", llm)
    .with_clear_memory_on_run(true);

// Or manually clear
agent.clear_memory();

// Get conversation history with response
let (answer, history) = agent.run_with_history("input").await?;
```

## Examples

Run the included example:

```bash
# Set your API key
export OPENAI_API_KEY=your-key-here

# Run the example
cargo run --example simple_agent
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | Your OpenAI API key | Yes (for OpenAI client) |

## Creating Your Own LLM Backend

```rust
use rustchain::{LLM, Message, Role, async_trait};

struct AnthropicClient {
    api_key: String,
}

#[async_trait]
impl LLM for AnthropicClient {
    async fn chat_completion(&self, messages: &[Message]) -> Result<String, rustchain::anyhow::Error> {
        // Convert messages to Anthropic format
        let anthropic_messages: Vec<_> = messages.iter().map(|m| {
            match m.role {
                Role::System => // handle system message
                Role::User => // handle user message
                Role::Assistant => // handle assistant message
            }
        }).collect();
        
        // Make API call to Anthropic
        // Return the response
        Ok("response".to_string())
    }
}
```

## License

MIT
