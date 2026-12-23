"""Before: deliberately tangled monitoring code."""

import json
import time
import urllib.request


def do_all(urls, filename):
    output = []
    for url in urls:
        start = time.time()
        try:
            response = urllib.request.urlopen(url)
            data = response.read()
            if response.status == 200:
                status = "UP"
            else:
                status = "DOWN"
            elapsed = (time.time() - start) * 1000
            output.append({"url": url, "status": status, "ms": elapsed, "bytes": len(data)})
        except:
            output.append({"url": url, "status": "DOWN", "ms": 0, "bytes": 0})
    file = open(filename, "w")
    file.write(json.dumps(output))
    file.close()
    return output
