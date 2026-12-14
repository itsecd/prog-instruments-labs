use clap::{Parser, Subcommand};
use log::info;
use netcat::Netcat;
use std::io::Write;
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
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format(|buf, record| {
            writeln!(
                buf,
                "[{} {} {}:{}] {}",
                buf.timestamp_millis(),
                record.level(),
                record.module_path().unwrap_or("unknown"),
                record.line().unwrap_or(0),
                record.args()
            )
        })
        .init();
    let args = Args::parse();
    info!("Rustcat started");
    let (mode, port, result) = match args.command {
        Command::Listen { port } => ("listen", port, Netcat::new(port).listen()),
        Command::Connect { port } => ("connect", port, Netcat::new(port).connect()),
    };
    match result {
        Ok(()) => {
            info!("Rustcat finished mode={mode} port={port}");
            ExitCode::SUCCESS
        }
        Err(_) => ExitCode::FAILURE,
    }
}
