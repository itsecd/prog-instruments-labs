import hashlib

def calculate_checksum(invalid_rows):
    data = ",".join(str(i) for i in sorted(invalid_rows)).encode("utf-8")
    return hashlib.md5(data).hexdigest()
