import hashlib
from pathlib import Path

source = Path("data/raw/telco.csv")  # Your input path.
source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
print(source_hash)
