use log::{debug, error, info, warn};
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
        let peer = stream
            .peer_addr()
            .inspect_err(|e| warn!("Cannot identify client error={e}"))?;
        info!("Client connected peer={peer}");
        let mut buffer = [0u8; 4096];
        loop {
            let size = stream
                .read(&mut buffer)
                .inspect_err(|e| warn!("Read failed peer={peer} error={e}"))?;
            if size == 0 {
                info!("Client disconnected peer={peer}");
                return Ok(());
            }
            stream
                .write_all(&buffer[..size])
                .inspect_err(|e| warn!("Echo write failed peer={peer} error={e}"))?;
            debug!("Echo sent peer={peer} bytes={size}");
        }
    }

    pub fn listen(&self) -> io::Result<()> {
        let listener = TcpListener::bind(self.address)
            .inspect_err(|e| error!("Bind failed address={} error={e}", self.address))?;
        let address = listener.local_addr().inspect_err(|e| {
            error!(
                "Server address lookup failed address={} error={e}",
                self.address
            )
        })?;
        info!("Echo server listening address={address}");
        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    thread::spawn(move || Self::handler(stream));
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    error!("Accept failed address={} error={e}", self.address);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    pub fn connect(&self) -> io::Result<()> {
        info!("Connecting to echo server address={}", self.address);
        let mut stream = TcpStream::connect(self.address)
            .inspect_err(|e| error!("Connection failed address={} error={e}", self.address))?;
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .inspect_err(|e| {
                error!(
                    "Setting read timeout failed address={} error={e}",
                    self.address
                )
            })?;
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .inspect_err(|e| {
                error!(
                    "Setting write timeout failed address={} error={e}",
                    self.address
                )
            })?;
        info!("Connected to echo server address={}", self.address);

        let mut input = io::stdin().lock();
        let mut output = io::stdout().lock();
        let mut line = String::new();
        loop {
            line.clear();
            let size = input
                .read_line(&mut line)
                .inspect_err(|e| error!("Reading stdin failed error={e}"))?;
            if size == 0 || line.trim() == "exit" {
                break;
            }
            stream.write_all(line.as_bytes()).inspect_err(|e| {
                error!("Sending message failed address={} error={e}", self.address)
            })?;
            debug!("Message sent address={} bytes={size}", self.address);
            let mut response = vec![0; size];
            stream.read_exact(&mut response).inspect_err(|e| {
                error!("Reading echo failed address={} error={e}", self.address)
            })?;
            if response != line.as_bytes() {
                error!("Echo mismatch address={} bytes={size}", self.address);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unexpected echo response",
                ));
            }
            debug!("Echo verified address={} bytes={size}", self.address);
            output
                .write_all(&response)
                .inspect_err(|e| error!("Writing stdout failed error={e}"))?;
            output
                .flush()
                .inspect_err(|e| error!("Flushing stdout failed error={e}"))?;
        }
        Ok(())
    }
}
