def request_site(url: str, timeout: float = 5.0) -> SiteResult:
    started = time.perf_counter()
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status_code = response.status
            body_size = 0

            while True:
                chunk = response.read(4096)
                if not chunk:
                    break
                body_size += len(chunk)

            error = None
    except urllib.error.HTTPError as exc:
        status_code, body_size, error = exc.code, None, str(exc)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        status_code, body_size, error = None, None, str(exc)

    elapsed = (time.perf_counter() - started) * 1000
    is_up = status_code is not None and 200 <= status_code < 400

    return SiteResult(
        url=url,
        status="UP" if is_up else "DOWN",
        status_code=status_code,
        elapsed_ms=elapsed,
        body_size=body_size,
        error=error,
    )
