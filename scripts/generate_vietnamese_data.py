"""Generate Vietnamese-instruction coding data (+ Vietnam geographic knowledge).

Writes data/raw/<language>/vietnamese_generated.jsonl for all 7 languages.
Python outputs are syntax-checked with `ast.parse` before being written.

Run from the project root:
    python scripts/generate_vietnamese_data.py
"""
from __future__ import annotations

import ast
import json
import random
import unicodedata
from pathlib import Path

RNG = random.Random(7)
ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"

records: dict[str, list[dict]] = {
    k: [] for k in ["javascript", "html", "css", "sql", "python", "csharp", "java"]
}


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def add(lang: str, instruction: str, output: str, context: str = "") -> None:
    """Add an example; ~30% of the time also add a no-diacritics variant (common in chat)."""
    if lang == "python":
        ast.parse(output)
    records[lang].append({"instruction": instruction, "input": context, "output": output})
    if RNG.random() < 0.3:
        records[lang].append(
            {"instruction": strip_diacritics(instruction), "input": strip_diacritics(context), "output": output}
        )


# ---------------------------------------------------------------- SQL (templated)
# (table, [(column, sql_type, sample_value)], filter_text_col, order_col)
ENTITIES = [
    ("Employee", [("Name", "VARCHAR(255) NOT NULL", "'Nguyen Van A'"), ("DOB", "DATE", "'1995-05-20'"), ("Salary", "DECIMAL(12, 2)", "15000000")], "Name", "Salary"),
    ("Student", [("FullName", "VARCHAR(255) NOT NULL", "'Tran Thi B'"), ("Age", "INT", "20"), ("Email", "VARCHAR(255)", "'b@example.com'")], "FullName", "Age"),
    ("Product", [("ProductName", "VARCHAR(255) NOT NULL", "'Ao thun'"), ("Price", "DECIMAL(12, 2) NOT NULL", "199000"), ("Stock", "INT DEFAULT 0", "50")], "ProductName", "Price"),
    ("Customer", [("FullName", "VARCHAR(255) NOT NULL", "'Le Van C'"), ("Phone", "VARCHAR(20)", "'0901234567'"), ("Address", "VARCHAR(500)", "'12 Nguyen Hue, Quan 1, TP. Ho Chi Minh'")], "FullName", "ID"),
    ("Orders", [("CustomerID", "INT NOT NULL", "1"), ("OrderDate", "DATETIME", "'2024-03-15 10:30:00'"), ("TotalAmount", "DECIMAL(14, 2)", "1250000")], None, "OrderDate"),
    ("Book", [("Title", "VARCHAR(255) NOT NULL", "'Lap trinh Python'"), ("Author", "VARCHAR(255)", "'Pham Van D'"), ("Year", "INT", "2023")], "Title", "Year"),
    ("Teacher", [("FullName", "VARCHAR(255) NOT NULL", "'Hoang Thi E'"), ("Subject", "VARCHAR(100)", "'Toan'"), ("Salary", "DECIMAL(12, 2)", "12000000")], "FullName", "Salary"),
    ("Invoice", [("InvoiceNo", "VARCHAR(30) NOT NULL", "'HD0001'"), ("IssuedDate", "DATE", "'2024-06-01'"), ("Amount", "DECIMAL(14, 2)", "3500000")], "InvoiceNo", "IssuedDate"),
    ("Supplier", [("CompanyName", "VARCHAR(255) NOT NULL", "'Cong ty TNHH ABC'"), ("TaxCode", "VARCHAR(20)", "'0312345678'"), ("City", "VARCHAR(100)", "'Ha Noi'")], "CompanyName", "ID"),
    ("Category", [("CategoryName", "VARCHAR(255) NOT NULL", "'Thoi trang'"), ("Description", "VARCHAR(500)", "'Quan ao va phu kien'")], "CategoryName", "ID"),
]

for table, cols, text_col, order_col in ENTITIES:
    names = ["ID"] + [c[0] for c in cols]
    col_list = ", ".join(names)
    cols_ddl = ",\n".join(f"    {n} {t}" for n, t, _ in cols)
    create = f"CREATE TABLE {table} (\n    ID INT PRIMARY KEY,\n{cols_ddl}\n);"
    for p in [
        f"Viết SQL code tạo một table {table} với một số column mẫu như: {col_list}",
        f"Viết câu lệnh SQL tạo bảng {table} gồm các cột {col_list}",
        f"Tạo bảng {table} với các cột: {col_list}",
    ]:
        add("sql", p, create)

    ctx = f"Table: {table}({col_list})"
    ins_cols = ", ".join(c[0] for c in cols)
    ins_vals = ", ".join(c[2] for c in cols)
    add("sql", f"Viết SQL thêm một dòng dữ liệu mới vào bảng {table}",
        f"INSERT INTO {table} ({ins_cols})\nVALUES ({ins_vals});", ctx)
    add("sql", f"Viết câu SQL lấy tất cả dữ liệu từ bảng {table}", f"SELECT * FROM {table};", ctx)
    add("sql", f"Viết SQL đếm số dòng trong bảng {table}", f"SELECT COUNT(*) AS Total FROM {table};", ctx)
    add("sql", f"Viết SQL xóa dòng có ID = 1 khỏi bảng {table}", f"DELETE FROM {table}\nWHERE ID = 1;", ctx)
    add("sql", f"Viết SQL xóa bảng {table} nếu nó tồn tại", f"DROP TABLE IF EXISTS {table};")
    c0 = cols[0]
    add("sql", f"Viết SQL cập nhật cột {c0[0]} của dòng có ID = 1 trong bảng {table}",
        f"UPDATE {table}\nSET {c0[0]} = {c0[2]}\nWHERE ID = 1;", ctx)
    add("sql", f"Viết SQL sắp xếp bảng {table} giảm dần theo {order_col}",
        f"SELECT * FROM {table}\nORDER BY {order_col} DESC;", ctx)
    if text_col:
        add("sql", f"Viết SQL tìm các dòng trong {table} có {text_col} chứa chữ 'an'",
            f"SELECT * FROM {table}\nWHERE {text_col} LIKE '%an%';", ctx)
    add("sql", f"Viết SQL thêm cột Note vào bảng {table} đã có",
        f"ALTER TABLE {table}\nADD COLUMN Note VARCHAR(500);", ctx)

# Relational / aggregate examples
add("sql", "Viết SQL lấy tổng doanh thu theo từng khách hàng",
    "SELECT c.ID, c.FullName, SUM(o.TotalAmount) AS Revenue\nFROM Customer c\nJOIN Orders o ON o.CustomerID = c.ID\nGROUP BY c.ID, c.FullName\nORDER BY Revenue DESC;",
    "Tables: Customer(ID, FullName), Orders(ID, CustomerID, TotalAmount)")
add("sql", "Viết SQL lấy 5 sản phẩm có giá cao nhất",
    "SELECT TOP 5 * FROM Product\nORDER BY Price DESC;", "Table: Product(ID, ProductName, Price, Stock) -- SQL Server")
add("sql", "Viết SQL lấy 5 sản phẩm có giá cao nhất",
    "SELECT * FROM Product\nORDER BY Price DESC\nLIMIT 5;", "Table: Product(ID, ProductName, Price, Stock) -- MySQL/PostgreSQL")

# ---------------------------------------------------------------- SQL: Vietnam geography
ADMIN_DDL = """CREATE TABLE Province (
    Code VARCHAR(2) PRIMARY KEY,
    Name NVARCHAR(100) NOT NULL,
    Region NVARCHAR(20),
    Latitude DECIMAL(9, 6),
    Longitude DECIMAL(9, 6)
);

CREATE TABLE District (
    Code VARCHAR(3) PRIMARY KEY,
    Name NVARCHAR(100) NOT NULL,
    ProvinceCode VARCHAR(2) NOT NULL REFERENCES Province(Code)
);

CREATE TABLE Ward (
    Code VARCHAR(5) PRIMARY KEY,
    Name NVARCHAR(100) NOT NULL,
    DistrictCode VARCHAR(3) NOT NULL REFERENCES District(Code)
);"""
for p in [
    "Viết SQL tạo các bảng đơn vị hành chính Việt Nam: Tỉnh/Thành phố, Quận/Huyện, Phường/Xã",
    "Thiết kế database địa chỉ Việt Nam gồm tỉnh thành, quận huyện, phường xã",
]:
    add("sql", p, ADMIN_DDL)
add("sql", "Viết SQL liệt kê các quận/huyện thuộc thành phố Hà Nội",
    "SELECT d.Code, d.Name\nFROM District d\nJOIN Province p ON p.Code = d.ProvinceCode\nWHERE p.Name = N'Hà Nội'\nORDER BY d.Name;",
    "Tables: Province(Code, Name), District(Code, Name, ProvinceCode)")
add("sql", "Viết SQL đếm số phường/xã của từng quận/huyện",
    "SELECT d.Name AS District, COUNT(w.Code) AS WardCount\nFROM District d\nLEFT JOIN Ward w ON w.DistrictCode = d.Code\nGROUP BY d.Name\nORDER BY WardCount DESC;",
    "Tables: District(Code, Name), Ward(Code, Name, DistrictCode)")
add("sql", "Viết SQL lấy địa chỉ đầy đủ gồm phường, quận, tỉnh của một phường",
    "SELECT CONCAT(w.Name, ', ', d.Name, ', ', p.Name) AS FullAddress\nFROM Ward w\nJOIN District d ON d.Code = w.DistrictCode\nJOIN Province p ON p.Code = d.ProvinceCode\nWHERE w.Code = '00001';",
    "Tables: Province, District, Ward")
add("sql", "Viết SQL liệt kê các tỉnh thành ở miền Trung",
    "SELECT Code, Name\nFROM Province\nWHERE Region = N'Miền Trung'\nORDER BY Name;", "Table: Province(Code, Name, Region)")
add("sql", "Viết SQL tính khoảng cách (km) từ tọa độ (21.0278, 105.8342) đến từng tỉnh bằng công thức Haversine (PostgreSQL)",
    "SELECT Name,\n  6371 * 2 * ASIN(SQRT(\n    POWER(SIN(RADIANS(Latitude - 21.0278) / 2), 2) +\n    COS(RADIANS(21.0278)) * COS(RADIANS(Latitude)) *\n    POWER(SIN(RADIANS(Longitude - 105.8342) / 2), 2)\n  )) AS DistanceKm\nFROM Province\nORDER BY DistanceKm;",
    "Table: Province(Code, Name, Latitude, Longitude)")
add("sql", "Viết SQL thêm dữ liệu 5 thành phố trực thuộc trung ương của Việt Nam vào bảng Province",
    "INSERT INTO Province (Code, Name, Region, Latitude, Longitude) VALUES\n('01', N'Hà Nội', N'Miền Bắc', 21.0278, 105.8342),\n('79', N'Thành phố Hồ Chí Minh', N'Miền Nam', 10.8231, 106.6297),\n('48', N'Đà Nẵng', N'Miền Trung', 16.0544, 108.2022),\n('31', N'Hải Phòng', N'Miền Bắc', 20.8449, 106.6881),\n('92', N'Cần Thơ', N'Miền Nam', 10.0452, 105.7469);",
    "Table: Province(Code, Name, Region, Latitude, Longitude)")
add("sql", "Viết SQL tạo bảng địa chỉ giao hàng cho khách hàng với tỉnh, quận, phường và địa chỉ chi tiết",
    "CREATE TABLE ShippingAddress (\n    ID INT PRIMARY KEY,\n    CustomerID INT NOT NULL,\n    ReceiverName NVARCHAR(255) NOT NULL,\n    Phone VARCHAR(20) NOT NULL,\n    ProvinceCode VARCHAR(2) NOT NULL,\n    DistrictCode VARCHAR(3) NOT NULL,\n    WardCode VARCHAR(5) NOT NULL,\n    StreetAddress NVARCHAR(500) NOT NULL,\n    IsDefault BIT DEFAULT 0\n);")

# ---------------------------------------------------------------- Python
PY = [
    ("Viết hàm Python kiểm tra một số có phải số nguyên tố không",
     "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True"),
    ("Viết hàm Python đảo ngược một chuỗi",
     "def reverse_string(s):\n    return s[::-1]"),
    ("Viết hàm Python tính giai thừa của n",
     "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result"),
    ("Viết hàm Python đếm số lần xuất hiện của mỗi từ trong một câu",
     "from collections import Counter\n\ndef count_words(sentence):\n    return Counter(sentence.lower().split())"),
    ("Viết hàm Python đọc file CSV và trả về danh sách các dòng dưới dạng dict",
     "import csv\n\ndef read_csv(path):\n    with open(path, newline='', encoding='utf-8') as f:\n        return list(csv.DictReader(f))"),
    ("Viết hàm Python định dạng số tiền theo kiểu Việt Nam (VND), ví dụ 1500000 thành 1.500.000 ₫",
     "def format_vnd(amount):\n    return f\"{amount:,.0f}\".replace(',', '.') + ' ₫'"),
    ("Viết hàm Python bỏ dấu tiếng Việt khỏi một chuỗi",
     "import unicodedata\n\ndef remove_vietnamese_accents(text):\n    text = text.replace('đ', 'd').replace('Đ', 'D')\n    normalized = unicodedata.normalize('NFD', text)\n    return ''.join(c for c in normalized if unicodedata.category(c) != 'Mn')"),
    ("Viết hàm Python tạo slug từ tiêu đề tiếng Việt, ví dụ 'Áo thun nam' thành 'ao-thun-nam'",
     "import re\nimport unicodedata\n\ndef slugify(title):\n    title = title.replace('đ', 'd').replace('Đ', 'D')\n    title = unicodedata.normalize('NFD', title)\n    title = ''.join(c for c in title if unicodedata.category(c) != 'Mn')\n    return re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')"),
    ("Viết hàm Python kiểm tra số điện thoại di động Việt Nam hợp lệ",
     "import re\n\ndef is_valid_vn_phone(phone):\n    return re.fullmatch(r'(0|\\+84)(3|5|7|8|9)\\d{8}', phone) is not None"),
    ("Viết hàm Python sắp xếp danh sách số theo thứ tự tăng dần không dùng sorted",
     "def bubble_sort(items):\n    items = list(items)\n    n = len(items)\n    for i in range(n):\n        for j in range(n - i - 1):\n            if items[j] > items[j + 1]:\n                items[j], items[j + 1] = items[j + 1], items[j]\n    return items"),
    ("Viết hàm Python tính khoảng cách giữa hai tọa độ (vĩ độ, kinh độ) theo km bằng công thức Haversine",
     "import math\n\ndef haversine_km(lat1, lon1, lat2, lon2):\n    r = 6371.0\n    p1, p2 = math.radians(lat1), math.radians(lat2)\n    dphi = math.radians(lat2 - lat1)\n    dlmb = math.radians(lon2 - lon1)\n    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2\n    return 2 * r * math.asin(math.sqrt(a))"),
    ("Viết hàm Python kiểm tra tọa độ có nằm trong lãnh thổ đất liền Việt Nam (hộp bao gần đúng) không",
     "def in_vietnam_bounds(lat, lon):\n    return 8.18 <= lat <= 23.39 and 102.14 <= lon <= 109.46"),
    ("Viết hàm Python tìm thành phố lớn gần nhất với một tọa độ cho trước",
     "import math\n\nCITIES = {\n    'Hà Nội': (21.0278, 105.8342),\n    'TP. Hồ Chí Minh': (10.8231, 106.6297),\n    'Đà Nẵng': (16.0544, 108.2022),\n    'Hải Phòng': (20.8449, 106.6881),\n    'Cần Thơ': (10.0452, 105.7469),\n}\n\ndef _dist(a, b):\n    r = 6371.0\n    p1, p2 = math.radians(a[0]), math.radians(b[0])\n    dphi = p2 - p1\n    dlmb = math.radians(b[1] - a[1])\n    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2\n    return 2 * r * math.asin(math.sqrt(h))\n\ndef nearest_city(lat, lon):\n    return min(CITIES, key=lambda name: _dist((lat, lon), CITIES[name]))"),
    ("Viết hàm Python tách địa chỉ Việt Nam dạng 'số nhà, phường, quận, tỉnh' thành các phần",
     "def parse_vn_address(address):\n    parts = [p.strip() for p in address.split(',')]\n    keys = ['street', 'ward', 'district', 'province']\n    return dict(zip(keys, parts))"),
]
for ins, out in PY:
    add("python", ins, out)

# Vietnamese <-> English programming glossary
GLOSSARY = [
    ("biến", "variable"), ("hàm", "function"), ("vòng lặp", "loop"), ("mảng", "array"),
    ("chuỗi", "string"), ("lớp", "class"), ("đối tượng", "object"), ("kế thừa", "inheritance"),
    ("đa hình", "polymorphism"), ("cơ sở dữ liệu", "database"), ("khóa chính", "primary key"),
    ("khóa ngoại", "foreign key"), ("truy vấn", "query"), ("ngoại lệ", "exception"),
    ("đệ quy", "recursion"), ("thuật toán", "algorithm"), ("giao diện", "interface"),
    ("bất đồng bộ", "asynchronous"), ("thư viện", "library"), ("gỡ lỗi", "debug"),
]
for vi, en in GLOSSARY:
    add("python", f"Thuật ngữ lập trình '{vi}' trong tiếng Anh là gì? Trả lời bằng comment Python",
        f"# '{vi}' trong tiếng Anh là: {en}")

# ---------------------------------------------------------------- JavaScript
JS = [
    ("Viết hàm JavaScript đảo ngược một chuỗi", "function reverseString(s) {\n  return s.split('').reverse().join('');\n}"),
    ("Viết hàm JavaScript kiểm tra số nguyên tố", "function isPrime(n) {\n  if (n < 2) return false;\n  for (let i = 2; i * i <= n; i++) {\n    if (n % i === 0) return false;\n  }\n  return true;\n}"),
    ("Viết hàm JavaScript định dạng số tiền theo tiền Việt Nam đồng", "function formatVND(amount) {\n  return new Intl.NumberFormat('vi-VN', { style: 'currency', currency: 'VND' }).format(amount);\n}"),
    ("Viết hàm JavaScript bỏ dấu tiếng Việt khỏi chuỗi", "function removeVietnameseAccents(text) {\n  return text\n    .replace(/đ/g, 'd')\n    .replace(/Đ/g, 'D')\n    .normalize('NFD')\n    .replace(/[\\u0300-\\u036f]/g, '');\n}"),
    ("Viết hàm JavaScript tạo slug từ tiêu đề tiếng Việt", "function slugify(title) {\n  return title\n    .replace(/đ/g, 'd')\n    .replace(/Đ/g, 'D')\n    .normalize('NFD')\n    .replace(/[\\u0300-\\u036f]/g, '')\n    .toLowerCase()\n    .replace(/[^a-z0-9]+/g, '-')\n    .replace(/^-+|-+$/g, '');\n}"),
    ("Viết hàm JavaScript kiểm tra số điện thoại Việt Nam hợp lệ", "function isValidVnPhone(phone) {\n  return /^(0|\\+84)(3|5|7|8|9)\\d{8}$/.test(phone);\n}"),
    ("Viết hàm JavaScript gọi API và lấy dữ liệu JSON bằng async/await", "async function fetchJson(url) {\n  const res = await fetch(url);\n  if (!res.ok) throw new Error(`HTTP ${res.status}`);\n  return res.json();\n}"),
    ("Viết hàm JavaScript tính khoảng cách giữa hai tọa độ theo km (Haversine)", "function haversineKm(lat1, lon1, lat2, lon2) {\n  const toRad = (d) => (d * Math.PI) / 180;\n  const R = 6371;\n  const dLat = toRad(lat2 - lat1);\n  const dLon = toRad(lon2 - lon1);\n  const a =\n    Math.sin(dLat / 2) ** 2 +\n    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;\n  return 2 * R * Math.asin(Math.sqrt(a));\n}"),
    ("Viết code JavaScript Leaflet tạo bản đồ tập trung vào Việt Nam với marker ở Hà Nội và TP. Hồ Chí Minh", "const map = L.map('map').setView([16.0, 106.0], 6);\n\nL.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {\n  attribution: '&copy; OpenStreetMap contributors',\n}).addTo(map);\n\nL.marker([21.0278, 105.8342]).addTo(map).bindPopup('Hà Nội');\nL.marker([10.8231, 106.6297]).addTo(map).bindPopup('TP. Hồ Chí Minh');"),
    ("Viết hàm JavaScript lấy vị trí hiện tại của người dùng bằng Geolocation API", "function getCurrentPosition() {\n  return new Promise((resolve, reject) => {\n    navigator.geolocation.getCurrentPosition(\n      (pos) => resolve({ lat: pos.coords.latitude, lon: pos.coords.longitude }),\n      reject\n    );\n  });\n}"),
    ("Viết hàm JavaScript tải danh sách tỉnh thành rồi điền vào thẻ select", "async function loadProvinces(url, selectEl) {\n  const provinces = await (await fetch(url)).json();\n  selectEl.innerHTML = provinces\n    .map((p) => `<option value=\"${p.code}\">${p.name}</option>`)\n    .join('');\n}"),
    ("Viết hàm JavaScript debounce với độ trễ tính bằng mili giây", "function debounce(fn, delayMs) {\n  let timer = null;\n  return function (...args) {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn.apply(this, args), delayMs);\n  };\n}"),
]
for ins, out in JS:
    add("javascript", ins, out)

# ---------------------------------------------------------------- C#
CS = [
    ("Viết phương thức C# kiểm tra số nguyên tố", "public static bool IsPrime(int n)\n{\n    if (n < 2) return false;\n    for (int i = 2; (long)i * i <= n; i++)\n    {\n        if (n % i == 0) return false;\n    }\n    return true;\n}"),
    ("Viết phương thức C# đảo ngược chuỗi", "public static string Reverse(string s)\n{\n    var chars = s.ToCharArray();\n    Array.Reverse(chars);\n    return new string(chars);\n}"),
    ("Viết phương thức C# định dạng tiền Việt Nam đồng", "public static string FormatVnd(decimal amount)\n{\n    return amount.ToString(\"C0\", new CultureInfo(\"vi-VN\"));\n}"),
    ("Viết phương thức C# bỏ dấu tiếng Việt", "public static string RemoveVietnameseAccents(string text)\n{\n    text = text.Replace('đ', 'd').Replace('Đ', 'D');\n    var normalized = text.Normalize(NormalizationForm.FormD);\n    var sb = new StringBuilder();\n    foreach (var c in normalized)\n    {\n        if (CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark)\n            sb.Append(c);\n    }\n    return sb.ToString().Normalize(NormalizationForm.FormC);\n}"),
    ("Viết phương thức C# tính khoảng cách Haversine (km) giữa hai tọa độ", "public static double HaversineKm(double lat1, double lon1, double lat2, double lon2)\n{\n    const double R = 6371.0;\n    double ToRad(double d) => d * Math.PI / 180.0;\n    double dLat = ToRad(lat2 - lat1);\n    double dLon = ToRad(lon2 - lon1);\n    double a = Math.Pow(Math.Sin(dLat / 2), 2) +\n               Math.Cos(ToRad(lat1)) * Math.Cos(ToRad(lat2)) * Math.Pow(Math.Sin(dLon / 2), 2);\n    return 2 * R * Math.Asin(Math.Sqrt(a));\n}"),
    ("Viết class C# Province biểu diễn tỉnh thành với mã, tên, vĩ độ và kinh độ", "public class Province\n{\n    public string Code { get; set; } = string.Empty;\n    public string Name { get; set; } = string.Empty;\n    public double Latitude { get; set; }\n    public double Longitude { get; set; }\n}"),
    ("Viết phương thức C# kiểm tra số điện thoại di động Việt Nam", "public static bool IsValidVnPhone(string phone)\n{\n    return Regex.IsMatch(phone, @\"^(0|\\+84)(3|5|7|8|9)\\d{8}$\");\n}"),
    ("Viết phương thức C# bất đồng bộ đọc file và trả về số dòng", "public static async Task<int> CountLinesAsync(string path)\n{\n    var lines = await File.ReadAllLinesAsync(path);\n    return lines.Length;\n}"),
    ("Viết truy vấn LINQ lọc các tỉnh ở miền Trung và sắp xếp theo tên", "var central = provinces\n    .Where(p => p.Region == \"Miền Trung\")\n    .OrderBy(p => p.Name)\n    .ToList();"),
]
for ins, out in CS:
    add("csharp", ins, out)

# ---------------------------------------------------------------- Java
JV = [
    ("Viết phương thức Java kiểm tra số nguyên tố", "public static boolean isPrime(int n) {\n    if (n < 2) return false;\n    for (int i = 2; (long) i * i <= n; i++) {\n        if (n % i == 0) return false;\n    }\n    return true;\n}"),
    ("Viết phương thức Java đảo ngược chuỗi", "public static String reverse(String s) {\n    return new StringBuilder(s).reverse().toString();\n}"),
    ("Viết phương thức Java định dạng tiền Việt Nam đồng", "public static String formatVnd(long amount) {\n    NumberFormat nf = NumberFormat.getCurrencyInstance(new Locale(\"vi\", \"VN\"));\n    return nf.format(amount);\n}"),
    ("Viết phương thức Java bỏ dấu tiếng Việt", "public static String removeVietnameseAccents(String text) {\n    text = text.replace('đ', 'd').replace('Đ', 'D');\n    String normalized = Normalizer.normalize(text, Normalizer.Form.NFD);\n    return normalized.replaceAll(\"\\\\p{M}\", \"\");\n}"),
    ("Viết phương thức Java tính khoảng cách Haversine (km) giữa hai tọa độ", "public static double haversineKm(double lat1, double lon1, double lat2, double lon2) {\n    final double R = 6371.0;\n    double dLat = Math.toRadians(lat2 - lat1);\n    double dLon = Math.toRadians(lon2 - lon1);\n    double a = Math.pow(Math.sin(dLat / 2), 2)\n            + Math.cos(Math.toRadians(lat1)) * Math.cos(Math.toRadians(lat2))\n            * Math.pow(Math.sin(dLon / 2), 2);\n    return 2 * R * Math.asin(Math.sqrt(a));\n}"),
    ("Viết class Java Province biểu diễn tỉnh thành với mã, tên, vĩ độ và kinh độ", "public class Province {\n    private final String code;\n    private final String name;\n    private final double latitude;\n    private final double longitude;\n\n    public Province(String code, String name, double latitude, double longitude) {\n        this.code = code;\n        this.name = name;\n        this.latitude = latitude;\n        this.longitude = longitude;\n    }\n\n    public String getCode() { return code; }\n    public String getName() { return name; }\n    public double getLatitude() { return latitude; }\n    public double getLongitude() { return longitude; }\n}"),
    ("Viết phương thức Java kiểm tra số điện thoại di động Việt Nam", "public static boolean isValidVnPhone(String phone) {\n    return phone.matches(\"^(0|\\\\+84)(3|5|7|8|9)\\\\d{8}$\");\n}"),
    ("Viết phương thức Java dùng JDBC lấy danh sách tên tỉnh từ bảng Province", "public static List<String> getProvinceNames(Connection conn) throws SQLException {\n    List<String> names = new ArrayList<>();\n    try (PreparedStatement ps = conn.prepareStatement(\"SELECT Name FROM Province ORDER BY Name\");\n         ResultSet rs = ps.executeQuery()) {\n        while (rs.next()) {\n            names.add(rs.getString(\"Name\"));\n        }\n    }\n    return names;\n}"),
]
for ins, out in JV:
    add("java", ins, out)

# ---------------------------------------------------------------- HTML
add("html", "Viết trang HTML cơ bản bằng tiếng Việt có tiêu đề, nội dung chính và chân trang",
    "<!DOCTYPE html>\n<html lang=\"vi\">\n<head>\n  <meta charset=\"UTF-8\">\n  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n  <title>Trang chủ</title>\n</head>\n<body>\n  <header>\n    <h1>Chào mừng</h1>\n  </header>\n  <main>\n    <p>Nội dung chính của trang.</p>\n  </main>\n  <footer>\n    <p>&copy; 2024</p>\n  </footer>\n</body>\n</html>")
add("html", "Viết form HTML đăng ký gồm họ tên, email, số điện thoại và nút gửi",
    "<form>\n  <label for=\"fullname\">Họ và tên</label>\n  <input type=\"text\" id=\"fullname\" name=\"fullname\" required>\n\n  <label for=\"email\">Email</label>\n  <input type=\"email\" id=\"email\" name=\"email\" required>\n\n  <label for=\"phone\">Số điện thoại</label>\n  <input type=\"tel\" id=\"phone\" name=\"phone\" pattern=\"(0|\\+84)(3|5|7|8|9)[0-9]{8}\">\n\n  <button type=\"submit\">Gửi</button>\n</form>")
add("html", "Viết form HTML chọn địa chỉ giao hàng gồm Tỉnh/Thành phố, Quận/Huyện, Phường/Xã",
    "<form>\n  <label for=\"province\">Tỉnh/Thành phố</label>\n  <select id=\"province\" name=\"province\" required>\n    <option value=\"\">-- Chọn Tỉnh/Thành phố --</option>\n  </select>\n\n  <label for=\"district\">Quận/Huyện</label>\n  <select id=\"district\" name=\"district\" required>\n    <option value=\"\">-- Chọn Quận/Huyện --</option>\n  </select>\n\n  <label for=\"ward\">Phường/Xã</label>\n  <select id=\"ward\" name=\"ward\" required>\n    <option value=\"\">-- Chọn Phường/Xã --</option>\n  </select>\n\n  <label for=\"street\">Số nhà, tên đường</label>\n  <input type=\"text\" id=\"street\" name=\"street\" required>\n</form>")
add("html", "Viết trang HTML hiển thị bản đồ Việt Nam bằng Leaflet",
    "<!DOCTYPE html>\n<html lang=\"vi\">\n<head>\n  <meta charset=\"UTF-8\">\n  <title>Bản đồ Việt Nam</title>\n  <link rel=\"stylesheet\" href=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.css\">\n  <style>#map { height: 500px; }</style>\n</head>\n<body>\n  <div id=\"map\"></div>\n  <script src=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.js\"></script>\n  <script>\n    const map = L.map('map').setView([16.0, 106.0], 6);\n    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {\n      attribution: '&copy; OpenStreetMap contributors'\n    }).addTo(map);\n  </script>\n</body>\n</html>")
add("html", "Viết bảng HTML danh sách sản phẩm gồm tên, giá và số lượng",
    "<table>\n  <thead>\n    <tr>\n      <th>Tên sản phẩm</th>\n      <th>Giá</th>\n      <th>Số lượng</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <td>Áo thun</td>\n      <td>199.000 ₫</td>\n      <td>50</td>\n    </tr>\n  </tbody>\n</table>")

# ---------------------------------------------------------------- CSS
add("css", "Viết CSS tạo lưới 3 cột responsive, chuyển thành 1 cột trên điện thoại",
    ".grid {\n  display: grid;\n  grid-template-columns: repeat(3, 1fr);\n  gap: 1rem;\n}\n\n@media (max-width: 600px) {\n  .grid {\n    grid-template-columns: 1fr;\n  }\n}")
add("css", "Viết CSS căn giữa một thẻ card có bo góc và đổ bóng nhẹ",
    ".card {\n  max-width: 400px;\n  margin: 0 auto;\n  padding: 1.5rem;\n  border-radius: 12px;\n  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);\n  background: #fff;\n}")
add("css", "Viết CSS cho thanh điều hướng ngang với các liên kết cách đều nhau",
    ".nav {\n  display: flex;\n  gap: 1rem;\n  padding: 0.75rem 1rem;\n  background: #1f2937;\n}\n\n.nav a {\n  color: #fff;\n  text-decoration: none;\n}\n\n.nav a:hover {\n  text-decoration: underline;\n}")
add("css", "Viết CSS cho khung bản đồ chiếm toàn bộ chiều rộng và cao 500px",
    "#map {\n  width: 100%;\n  height: 500px;\n  border-radius: 8px;\n}")
add("css", "Viết CSS cho nút bấm màu xanh có hiệu ứng khi rê chuột",
    ".btn {\n  padding: 0.6rem 1.2rem;\n  border: none;\n  border-radius: 6px;\n  background: #2563eb;\n  color: #fff;\n  cursor: pointer;\n  transition: background 0.2s;\n}\n\n.btn:hover {\n  background: #1d4ed8;\n}")
add("css", "Viết CSS cho bảng có viền mỏng và dòng xen kẽ màu",
    "table {\n  width: 100%;\n  border-collapse: collapse;\n}\n\nth, td {\n  border: 1px solid #e5e7eb;\n  padding: 0.5rem 0.75rem;\n}\n\ntbody tr:nth-child(even) {\n  background: #f9fafb;\n}")

# ---------------------------------------------------------------- write
for lang, rows in records.items():
    out_dir = ROOT / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "vietnamese_generated.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{lang}: {len(rows)} -> {path}")
print("total:", sum(len(v) for v in records.values()))
