//! Simple Agent Example
//!
//! This example demonstrates how to create a basic agent with custom tools.
//!
//! Run with: `cargo run --example simple_agent`
//!
//! Required environment variable:
//! - OPENAI_API_KEY

use rustchain::{Agent, OpenAIClient, Tool, async_trait, json, Value};
use std::io::{self, Write};
use std::sync::Arc;

/// A simple calculator tool that can perform basic arithmetic
#[derive(Debug)]
struct Calculator;

#[async_trait]
impl Tool for Calculator {
    fn name(&self) -> &str {
        "calculator"
    }

    fn description(&self) -> &str {
        "Performs basic arithmetic operations. \
         Input should be a JSON object with 'operation' (add, subtract, multiply, divide) \
         and 'a', 'b' as numbers. Example: {\"operation\": \"add\", \"a\": 5, \"b\": 3}"
    }

    async fn call(&self, input: Value) -> Result<Value, rustchain::anyhow::Error> {
        let operation = input["operation"]
            .as_str()
            .ok_or_else(|| rustchain::anyhow::anyhow!("Missing 'operation' field"))?;

        let a = input["a"]
            .as_f64()
            .ok_or_else(|| rustchain::anyhow::anyhow!("Missing or invalid 'a' field"))?;

        let b = input["b"]
            .as_f64()
            .ok_or_else(|| rustchain::anyhow::anyhow!("Missing or invalid 'b' field"))?;

        let result = match operation {
            "add" => a + b,
            "subtract" => a - b,
            "multiply" => a * b,
            "divide" => {
                if b == 0.0 {
                    return Err(rustchain::anyhow::anyhow!("Division by zero"));
                }
                a / b
            }
            _ => return Err(rustchain::anyhow::anyhow!("Unknown operation: {}", operation)),
        };

        Ok(json!({
            "operation": operation,
            "a": a,
            "b": b,
            "result": result
        }))
    }
}

/// A tool that returns the current time
#[derive(Debug)]
struct CurrentTime;

#[async_trait]
impl Tool for CurrentTime {
    fn name(&self) -> &str {
        "current_time"
    }

    fn description(&self) -> &str {
        "Returns the current date and time. No input required."
    }

    async fn call(&self, _input: Value) -> Result<Value, rustchain::anyhow::Error> {
        let now = chrono::Local::now();
        Ok(json!({
            "datetime": now.to_rfc3339(),
            "formatted": now.format("%Y-%m-%d %H:%M:%S").to_string(),
            "timezone": now.format("%Z").to_string()
        }))
    }
}

/// A simple echo tool for testing
#[derive(Debug)]
struct Echo;

#[async_trait]
impl Tool for Echo {
    fn name(&self) -> &str {
        "echo"
    }

    fn description(&self) -> &str {
        "Echoes back the input. Input: {\"message\": \"your message\"}"
    }

    async fn call(&self, input: Value) -> Result<Value, rustchain::anyhow::Error> {
        let message = input["message"]
            .as_str()
            .unwrap_or("No message provided");
        
        Ok(json!({
            "echoed": message
        }))
    }
}

#[tokio::main]
async fn main() -> Result<(), rustchain::anyhow::Error> {
    // Load environment variables from .env file if present
    dotenv::dotenv().ok();

    // Initialize the LLM (OpenAI)
    let llm = Arc::new(OpenAIClient::from_env()?);

    // Create the agent with a simple system prompt
    let mut agent = Agent::new(
        "SimpleBot",
        "You are a helpful assistant that can perform calculations, tell the time, and echo messages. \
         Be concise in your responses.",
        llm,
    )
    .with_max_iterations(10)
    .with_verbose(true);

    // Register tools
    agent.register_tool(Calculator);
    agent.register_tool(CurrentTime);
    agent.register_tool(Echo);

    println!("🤖 SimpleBot initialized!");
    println!("Available tools: calculator, current_time, echo");
    println!("Type 'exit' to quit\n");

    // Interactive loop
    loop {
        print!("You: ");
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let input = input.trim();

        if input.is_empty() {
            continue;
        }
        if input.eq_ignore_ascii_case("exit") || input.eq_ignore_ascii_case("quit") {
            println!("Goodbye!");
            break;
        }

        println!();

        match agent.run(input).await {
            Ok(_) => {
                println!("\n---\n");
            }
            Err(e) => {
                println!("Error: {}\n", e);
            }
        }
    }

    Ok(())
}
