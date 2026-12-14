use std::io::{self, BufRead, Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

pub struct Netcat {
    address: SocketAddrV4,
}

impl Netcat {
    pub fn new(port: u16) -> Self {
        Self {
            address: SocketAddrV4::new(Ipv4Addr::LOCALHOST, port),
        }
    }

    fn handler(mut stream: TcpStream) -> io::Result<()> {
        let mut buffer = [0u8; 4096];
        loop {
            let size = stream.read(&mut buffer)?;
            if size == 0 {
                return Ok(());
            }
            stream.write_all(&buffer[..size])?;
        }
    }

    pub fn listen(&self) -> io::Result<()> {
        let listener = TcpListener::bind(self.address)?;
        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    thread::spawn(move || {
                        if let Err(e) = Self::handler(stream) {
                            eprintln!("Echo session interrupted error={e}");
                        }
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    pub fn connect(&self) -> io::Result<()> {
        let mut stream = TcpStream::connect(self.address)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;

        let mut input = io::stdin().lock();
        let mut output = io::stdout().lock();
        let mut line = String::new();
        loop {
            line.clear();
            let size = input.read_line(&mut line)?;
            if size == 0 || line.trim() == "exit" {
                break;
            }
            stream.write_all(line.as_bytes())?;
            let mut response = vec![0; size];
            stream.read_exact(&mut response)?;
            if response != line.as_bytes() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unexpected echo response",
                ));
            }
            output.write_all(&response)?;
            output.flush()?;
        }
        Ok(())
    }
}
