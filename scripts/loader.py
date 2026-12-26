import hashlib
import json

def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

def seed_for(seed, *scope):
    return int(digest([int(seed), *scope])[:16], 16)
