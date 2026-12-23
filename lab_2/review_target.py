"""Intentionally flawed review sample. Do not use in production."""

import json
import urllib.request

CACHE = {}


def get_sites(path):
    f = open(path)
    data = f.read().split("\n")
    result = []
    for x in data:
        if x != "":
            result.append(x.split(","))
    return result


def check(url):
    if url in CACHE:
        return CACHE[url]
    try:
        r = urllib.request.urlopen(url)
        body = r.read()
        if r.status == 200:
            result = {"ok": True, "size": len(body)}
        else:
            result = {"ok": False, "size": len(body)}
        CACHE[url] = result
        return result
    except:
        return {"ok": False, "size": 0}


def run(path, output):
    sites = get_sites(path)
    result = {}
    for site in sites:
        name = site[0]
        url = site[1]
        result[name] = check(url)
    f = open(output, "w")
    f.write(json.dumps(result))
    return result
