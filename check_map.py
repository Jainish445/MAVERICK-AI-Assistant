import sqlite3, os

path = r"map_assets\india.mbtiles"

if not os.path.exists(path):
    print("ERROR: File not found.")
    raise SystemExit

size_mb = os.path.getsize(path) / (1024**2)
print(f"File size : {size_mb:.0f} MB")

conn = sqlite3.connect(path)
tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
print(f"Tables    : {tables}")

tile_count = conn.execute("SELECT COUNT(*) FROM tiles").fetchone()[0]
print(f"Tile count: {tile_count:,}")

meta = dict(conn.execute("SELECT name, value FROM metadata").fetchall())
print(f"Min zoom  : {meta.get('minzoom')}")
print(f"Max zoom  : {meta.get('maxzoom')}")
print(f"Bounds    : {meta.get('bounds')}")
conn.close()

if tile_count > 100000:
    print("\n✓ india.mbtiles looks good — ready to use!")
else:
    print("\n✗ Tile count is too low — build may not have finished.")
