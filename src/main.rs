//! RustChain CLI
//!
//! This is a library - use it by adding rustchain to your Cargo.toml.
//! See the examples for usage patterns.

fn main() {
    println!("🦀 RustChain - LLM Agent Framework");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();
    println!("RustChain is a library for building LLM-powered agents.");
    println!();
    println!("To run the example:");
    println!("  cargo run --example simple_agent");
    println!();
    println!("To use as a library, add to your Cargo.toml:");
    println!("  [dependencies]");
    println!("  rustchain = {{ git = \"https://github.com/aaladaruncc/rustchain\" }}");
    println!();
    println!("Quick start:");
    println!();
    println!("  use rustchain::{{Agent, OpenAIClient, Tool, async_trait, json, Value}};");
    println!("  use std::sync::Arc;");
    println!();
    println!("  #[derive(Debug)]");
    println!("  struct MyTool;");
    println!();
    println!("  #[async_trait]");
    println!("  impl Tool for MyTool {{");
    println!("      fn name(&self) -> &str {{ \"my_tool\" }}");
    println!("      fn description(&self) -> &str {{ \"Does something useful\" }}");
    println!("      async fn call(&self, input: Value) -> Result<Value, anyhow::Error> {{");
    println!("          Ok(json!({{\"result\": \"success\"}}))");
    println!("      }}");
    println!("  }}");
    println!();
    println!("  #[tokio::main]");
    println!("  async fn main() -> Result<(), anyhow::Error> {{");
    println!("      let llm = Arc::new(OpenAIClient::from_env()?);");
    println!("      let mut agent = Agent::new(\"MyBot\", \"You are helpful.\", llm);");
    println!("      agent.register_tool(MyTool);");
    println!("      let answer = agent.run(\"Hello!\").await?;");
    println!("      Ok(())");
    println!("  }}");
}
