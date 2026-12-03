"""Generate geography training examples from real Vietnam administrative data.

Input : data/geo/vn_divisions.json  (63 provinces + districts, from provinces.open-api.vn)
Output: data/raw/<lang>/geo_generated.jsonl

Run from the project root:
    python scripts/generate_geo_data.py
"""
from __future__ import annotations

import ast
import json
import random
import unicodedata
from pathlib import Path

RNG = random.Random(11)
ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "data" / "geo" / "vn_divisions.json").read_text(encoding="utf-8"))

out: dict[str, list[dict]] = {k: [] for k in ["sql", "python", "javascript", "csharp", "java", "html"]}


def strip(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def short(name: str) -> str:
    for prefix in ("Thành phố ", "Tỉnh "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def L(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def q(s: str) -> str:
    return s.replace("'", "''")


def add(lang: str, instruction: str, code: str, context: str = "") -> None:
    if lang == "python":
        ast.parse(code)
    out[lang].append({"instruction": instruction, "input": context, "output": code})
    if RNG.random() < 0.25:
        out[lang].append({"instruction": strip(instruction), "input": context, "output": code})


# All provinces: schema-consistent INSERT and lookup helpers
rows = ",\n".join(
    f"({p['code']}, N'{q(p['name'])}', N'{p['division_type']}', {p['phone_code']})" for p in DATA
)
add("sql", "Viết SQL thêm tất cả 63 tỉnh thành của Việt Nam vào bảng Province",
    f"INSERT INTO Province (Code, Name, Type, PhoneCode) VALUES\n{rows};",
    "Table: Province(Code, Name, Type, PhoneCode)")
add("sql", "Viết SQL liệt kê các thành phố trực thuộc trung ương",
    "SELECT Code, Name FROM Province\nWHERE Type = N'thành phố trung ương'\nORDER BY Name;",
    "Table: Province(Code, Name, Type, PhoneCode)")

central = [p for p in DATA if p["division_type"] == "thành phố trung ương"]
add("python", "Viết danh sách Python các thành phố trực thuộc trung ương của Việt Nam",
    "CENTRAL_CITIES = [\n" + "".join(f"    {L(p['name'])},\n" for p in central) + "]")
add("python", "Viết dict Python ánh xạ tên tỉnh thành sang mã vùng điện thoại",
    "AREA_CODES = {\n" + "".join(f"    {L(short(p['name']))}: '0{p['phone_code']}',\n" for p in DATA) + "}")
add("javascript", "Viết object JavaScript ánh xạ tên tỉnh thành sang mã vùng điện thoại",
    "const AREA_CODES = {\n" + "".join(f"  {L(short(p['name']))}: '0{p['phone_code']}',\n" for p in DATA) + "};")
add("csharp", "Viết Dictionary C# ánh xạ tên tỉnh thành sang mã vùng điện thoại",
    "var areaCodes = new Dictionary<string, string>\n{\n" + "".join(f"    [{L(short(p['name']))}] = \"0{p['phone_code']}\",\n" for p in DATA) + "};")
add("java", "Viết Map Java ánh xạ tên tỉnh thành sang mã vùng điện thoại",
    "Map<String, String> areaCodes = Map.ofEntries(\n" + ",\n".join(f"    Map.entry({L(short(p['name']))}, \"0{p['phone_code']}\")" for p in DATA) + "\n);")
add("html", "Viết thẻ select HTML chứa tất cả các tỉnh thành Việt Nam",
    "<select id=\"province\" name=\"province\">\n  <option value=\"\">-- Chọn Tỉnh/Thành phố --</option>\n"
    + "".join(f"  <option value=\"{p['code']}\">{p['name']}</option>\n" for p in DATA) + "</select>")

# Per-province examples
for p in DATA:
    name, sname, code = p["name"], short(p["name"]), p["code"]
    districts = p.get("districts", [])
    ctx = "Table: District(Code, Name, ProvinceCode)"

    for ins in [
        f"Viết SQL liệt kê các quận/huyện của {name}",
        f"Cho tôi câu SQL lấy danh sách quận huyện thuộc {sname}",
        f"Viết SQL tìm tất cả quận huyện trong {sname}",
    ]:
        add("sql", ins, f"SELECT Code, Name\nFROM District\nWHERE ProvinceCode = {code}\nORDER BY Name;",
            "Table: District(Code, Name, ProvinceCode)")

    add("sql", f"Viết SQL đếm số quận/huyện của {sname}",
        f"SELECT COUNT(*) AS DistrictCount\nFROM District\nWHERE ProvinceCode = {code};", ctx)
    add("sql", f"Viết SQL lấy mã vùng điện thoại của {sname}",
        f"SELECT PhoneCode FROM Province\nWHERE Code = {code};", "Table: Province(Code, Name, Type, PhoneCode)")
    add("sql", f"Viết SQL tìm tỉnh thành có tên là {sname}",
        f"SELECT * FROM Province\nWHERE Name LIKE N'%{q(sname)}%';", "Table: Province(Code, Name, Type, PhoneCode)")

    if districts:
        vals = ",\n".join(f"({d['code']}, N'{q(d['name'])}', {code})" for d in districts)
        for ins in [
            f"Viết SQL thêm tất cả quận/huyện của {name} vào bảng District",
            f"Viết câu INSERT danh sách quận huyện của {sname}",
        ]:
            add("sql", ins, f"INSERT INTO District (Code, Name, ProvinceCode) VALUES\n{vals};", ctx)

        names = "".join(f"    {L(d['name'])},\n" for d in districts)
        add("python", f"Viết danh sách Python các quận/huyện của {name}",
            f"DISTRICTS = [\n{names}]")
        add("javascript", f"Viết mảng JavaScript các quận/huyện của {name}",
            "const districts = [\n" + "".join(f"  {L(d['name'])},\n" for d in districts) + "];")
        add("csharp", f"Viết List C# các quận/huyện của {name}",
            "var districts = new List<string>\n{\n" + "".join(f"    {L(d['name'])},\n" for d in districts) + "};")
        add("java", f"Viết List Java các quận/huyện của {name}",
            "List<String> districts = List.of(\n" + ",\n".join(f"    {L(d['name'])}" for d in districts) + "\n);")

    add("python", f"Viết hàm Python trả về mã vùng điện thoại của {sname}",
        f"def get_area_code():\n    return '0{p['phone_code']}'")

# Cross-province SQL
add("sql", "Viết SQL liệt kê các quận/huyện của một tỉnh theo tên tỉnh",
    "SELECT d.Code, d.Name\nFROM District d\nJOIN Province p ON p.Code = d.ProvinceCode\nWHERE p.Name LIKE N'%' + @ProvinceName + N'%'\nORDER BY d.Name;",
    "Tables: Province(Code, Name), District(Code, Name, ProvinceCode)")
add("sql", "Viết SQL xếp hạng tỉnh thành theo số lượng quận/huyện",
    "SELECT p.Name, COUNT(d.Code) AS DistrictCount\nFROM Province p\nLEFT JOIN District d ON d.ProvinceCode = p.Code\nGROUP BY p.Name\nORDER BY DistrictCount DESC;",
    "Tables: Province(Code, Name), District(Code, Name, ProvinceCode)")

# Map code with real city coordinates (well-known values)
CITIES = [("Hà Nội", 21.0278, 105.8342), ("Thành phố Hồ Chí Minh", 10.8231, 106.6297),
          ("Đà Nẵng", 16.0544, 108.2022), ("Hải Phòng", 20.8449, 106.6881), ("Cần Thơ", 10.0452, 105.7469),
          ("Huế", 16.4637, 107.5909), ("Nha Trang", 12.2388, 109.1967), ("Đà Lạt", 11.9404, 108.4583)]
for city, lat, lon in CITIES:
    for ins in [f"Viết code JavaScript hiển thị bản đồ {city} bằng Leaflet",
                f"Tạo bản đồ Leaflet tập trung vào {city}"]:
        add("javascript", ins,
            f"const map = L.map('map').setView([{lat}, {lon}], 12);\n\nL.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{\n  attribution: '&copy; OpenStreetMap contributors',\n}}).addTo(map);\n\nL.marker([{lat}, {lon}]).addTo(map).bindPopup('{city}');")
    add("html", f"Viết trang HTML hiển thị bản đồ {city} bằng Leaflet",
        f"<!DOCTYPE html>\n<html lang=\"vi\">\n<head>\n  <meta charset=\"UTF-8\">\n  <title>Bản đồ {city}</title>\n  <link rel=\"stylesheet\" href=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.css\">\n  <style>#map {{ height: 500px; }}</style>\n</head>\n<body>\n  <div id=\"map\"></div>\n  <script src=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.js\"></script>\n  <script>\n    const map = L.map('map').setView([{lat}, {lon}], 12);\n    L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png').addTo(map);\n    L.marker([{lat}, {lon}]).addTo(map).bindPopup('{city}');\n  </script>\n</body>\n</html>")
    add("python", f"Viết hàm Python trả về tọa độ (vĩ độ, kinh độ) của {city}",
        f"def get_coordinates():\n    return ({lat}, {lon})")

HAV = (
    "import math\n\ndef haversine_km(lat1, lon1, lat2, lon2):\n    r = 6371.0\n    p1, p2 = math.radians(lat1), math.radians(lat2)\n"
    "    dphi = math.radians(lat2 - lat1)\n    dlmb = math.radians(lon2 - lon1)\n"
    "    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2\n    return 2 * r * math.asin(math.sqrt(a))\n"
)
for i, (c1, la1, lo1) in enumerate(CITIES):
    for c2, la2, lo2 in CITIES[i + 1:]:
        add("python", f"Viết hàm Python tính khoảng cách giữa {c1} và {c2}",
            f"{HAV}\ndistance = haversine_km({la1}, {lo1}, {la2}, {lo2})")

for lang, rows_ in out.items():
    path = ROOT / "data" / "raw" / lang / "geo_generated.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows_:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(lang, len(rows_))
