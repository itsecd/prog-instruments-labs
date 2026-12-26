use clap::{Parser, Subcommand};
use netcat::Netcat;
use std::process::ExitCode;

mod netcat;

#[derive(Parser, Debug)]
#[command(version, about = "Rustcat local TCP echo")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Start a local echo server
    Listen {
        #[arg(short, long, default_value_t = 1337)]
        port: u16,
    },
    /// Send lines to a local echo server
    Connect {
        #[arg(short, long, default_value_t = 1337)]
        port: u16,
    },
}

fn main() -> ExitCode {
    let args = Args::parse();
    let (mode, port, result) = match args.command {
        Command::Listen { port } => ("listen", port, Netcat::new(port).listen()),
        Command::Connect { port } => ("connect", port, Netcat::new(port).connect()),
    };
    match result {
        Ok(()) => {
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Rustcat failed mode={mode} port={port} error={e}");
            ExitCode::FAILURE
        }
    }
}
