"""Draft of the group report as a Word file, on the DUT (Bách Khoa Đà Nẵng) cover template.

    python scripts/build_report.py --template <LTDD_BAOCAO_EngMate.docx>

Keeps the template's cover page, styles and page setup, replaces the body.
Result tables are filled from results/<run>/metrics.json when those runs exist;
everything not known yet is written as a yellow [[...]] placeholder. Re-run after new results.
Writes reports/BaoCao_EuroSAT_nhap.docx.
"""
import argparse
import copy
import json
import os
import re

import docx
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt

OUT = "reports/BaoCao_EuroSAT_nhap.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


# ---------- results ----------

def load(run):
    p = f"results/{run}/metrics.json"
    if not os.path.exists(p):
        return None
    with open(p) as f:
        m = json.load(f)
    return m if "data" in m else None  # runs without "data" are the old pretrained runs: not used


R = {k: load(k) for k in ["mobilenetv2_eu", "mobilenetv2_euvn", "mobilenetv2_euvn_cm", "resnet18_eu"]}


def pct(x):
    return f"{100 * x:.2f}%".replace(".", ",")


def num(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def get(run, *keys, fmt=pct):
    m = R.get(run)
    try:
        for k in keys:
            m = m[k]
        return fmt(m)
    except (TypeError, KeyError):
        return "[[chờ]]"


# ---------- document helpers ----------

class Doc:
    def __init__(self, template):
        self.d = docx.Document(template)
        body = self.d.element.body
        els = list(body.iterchildren())
        # template: 0-14 cover, 15 "MỤC LỤC", 16 TOC field, 17 page break, then the old report
        for el in els[18:]:
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        self.body = body
        self.cover = els[:18]
        self.tab = self.fig = 0
        self.chapter = 0

    def _p(self, style="Normal"):
        # look styles up by id: the template's style names do not match python-docx's built-in names
        sid = style.replace(" ", "")
        return self.d.add_paragraph(style=next(s for s in self.d.styles if s.style_id == sid))

    def runs(self, p, text, size=None, italic=False, bold=False):
        # **bold** and [[placeholder]] (yellow) inline markup
        for part in re.split(r"(\*\*.+?\*\*|\[\[.+?\]\])", text):
            if not part:
                continue
            r = p.add_run(part.strip("*") if part.startswith("**") else part)
            r.bold = bold or part.startswith("**")
            r.italic = italic
            if size:
                r.font.size = Pt(size)
            if part.startswith("[["):
                r.text = "[" + part[2:-2] + "]"
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        return p

    def h1(self, text):
        if text.startswith("CHƯƠNG") or text.startswith("PHỤ LỤC"):
            self.chapter = self.chapter + 1 if text.startswith("CHƯƠNG") else text.split()[2][0]
            self.tab = self.fig = 0
        p = self.runs(self._p("Heading 1"), text)
        p.paragraph_format.page_break_before = True  # every chapter starts on a new page

    def h2(self, text):
        self.runs(self._p("Heading 2"), text)

    def para(self, text):
        p = self._p()
        pf = p.paragraph_format
        pf.first_line_indent = Cm(1)
        pf.space_before, pf.space_after = Pt(0), Pt(6)
        pf.line_spacing = Pt(15.6)
        p.alignment = 3  # justify
        return self.runs(p, text)

    def item(self, text):
        p = self.para("– " + text)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(1)
        return p

    def caption(self, text, above):
        p = self._p()
        p.alignment = 1
        pf = p.paragraph_format
        pf.space_before, pf.space_after = (Pt(6), Pt(4)) if above else (Pt(3), Pt(10))
        pf.keep_with_next = above
        self.runs(p, text, size=12, italic=True)

    def table(self, title, header, rows, widths):
        self.tab += 1
        self.caption(f"Bảng {self.chapter}.{self.tab}. {title}", above=True)
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        t.autofit = False
        total = sum(widths)
        widths = [w * 16.0 / total for w in widths]  # text width is 16 cm
        for r, values in enumerate([header] + rows):
            for c, v in enumerate(values):
                cell = t.cell(r, c)
                cell.width = Cm(widths[c])
                tcPr = cell._tc.get_or_add_tcPr()
                tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}>' + "".join(
                    f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
                    for s in ("top", "left", "bottom", "right")) + "</w:tcBorders>"))
                if r == 0:
                    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="E7E9EE"/>'))
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.alignment = 1 if (r == 0 or c > 0) else 0
                self.runs(p, str(v), size=11, bold=r == 0)
        hdr = t.rows[0]._tr.get_or_add_trPr()
        hdr.append(parse_xml(f'<w:tblHeader {nsdecls("w")} w:val="true"/>'))
        self._p().paragraph_format.space_after = Pt(0)

    def figure(self, path, title, width=15):
        self.fig += 1
        p = self._p()
        p.alignment = 1
        p.paragraph_format.keep_with_next = True
        if os.path.exists(path):
            p.add_run().add_picture(path, width=Cm(width))
        else:
            self.runs(p, f"[[Hình chưa có: {path}]]")
        self.caption(f"Hình {self.chapter}.{self.fig}. {title}", above=False)

    def page_break(self):
        self._p().add_run().add_break(docx.enum.text.WD_BREAK.PAGE)

    def set_cover(self, mapping, table_rows):
        for el in self.cover:
            if el.tag != qn("w:p"):
                continue
            ts = el.findall(".//" + qn("w:t"))
            text = "".join(t.text for t in ts)
            if text in mapping and ts:
                ts[0].text = mapping[text]
                for t in ts[1:]:
                    t.text = ""
                if "[" in mapping[text]:
                    for r in el.findall(qn("w:r")):
                        rpr = r.find(qn("w:rPr"))
                        if rpr is None:
                            rpr = parse_xml(f"<w:rPr {nsdecls('w')}/>")
                            r.insert(0, rpr)
                        rpr.append(parse_xml(f'<w:highlight {nsdecls("w")} w:val="yellow"/>'))
        tbl = next(el for el in self.cover if el.tag == qn("w:tbl"))
        rows = tbl.findall(qn("w:tr"))
        for tr, values in zip(rows[1:], table_rows):
            for tc, v in zip(tr.findall(qn("w:tc")), values):
                ts = tc.findall(".//" + qn("w:t"))
                ts[0].text = v
                for t in ts[1:]:
                    t.text = ""

    def reset_toc(self):
        # drop the old report's cached TOC entries; Word rebuilds it (updateFields on open)
        sdt = next(el for el in self.cover if el.tag == qn("w:sdt"))
        content = sdt.find(qn("w:sdtContent"))
        for el in list(content):
            content.remove(el)
        content.append(parse_xml(
            f'<w:p {nsdecls("w")}><w:pPr><w:pStyle w:val="TOC1"/></w:pPr>'
            '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            '<w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            '<w:r><w:t>Nhấn chuột phải vào đây, chọn Update Field để tạo mục lục.</w:t></w:r>'
            '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>'))
        settings = self.d.settings.element
        # Word checks the order of these elements: hide* right after zoom, updateFields before compat
        # (hide*: Vietnamese text gets no spell-check underlines from an English dictionary)
        zoom = settings.find(qn("w:zoom"))
        for tag in ("hideGrammaticalErrors", "hideSpellingErrors"):
            if settings.find(qn(f"w:{tag}")) is None:
                zoom.addnext(parse_xml(f'<w:{tag} {nsdecls("w")}/>'))
        if settings.find(qn("w:updateFields")) is None:
            settings.find(qn("w:compat")).addprevious(parse_xml(f'<w:updateFields {nsdecls("w")} w:val="true"/>'))
        rpr = self.d.styles.element.find(qn("w:docDefaults")).find(".//" + qn("w:rPr"))
        lang = rpr.find(qn("w:lang"))
        if lang is None:
            lang = parse_xml(f'<w:lang {nsdecls("w")}/>')
            rpr.append(lang)
        for lang in self.d.styles.element.iter(qn("w:lang")):  # styles may set their own language
            lang.set(qn("w:val"), "vi-VN")

    def save(self, path):
        # the final section properties must stay the last child of the body
        sect = self.body.find(qn("w:sectPr"))
        self.body.remove(sect)
        self.body.append(sect)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.d.save(path)


# ---------- content ----------

def write(doc):
    eu, euvn, cm = "mobilenetv2_eu", "mobilenetv2_euvn", "mobilenetv2_euvn_cm"

    doc.runs(doc._p("Heading 1"), "LỜI MỞ ĐẦU")
    doc.para("Ảnh vệ tinh được chụp liên tục trên toàn bộ bề mặt Trái Đất. Chương trình Copernicus của châu Âu "
             "cung cấp miễn phí ảnh Sentinel-2 với độ phân giải 10 m, lặp lại khoảng năm ngày một lần. Lượng ảnh "
             "lớn như vậy không thể phân loại thủ công, nên cần mô hình tự động nhận biết một vùng đất là rừng, "
             "ruộng, khu dân cư hay sông hồ. Kết quả này phục vụ cập nhật bản đồ sử dụng đất, theo dõi đô thị hóa, "
             "quản lý rừng và tài nguyên nước.")
    doc.para("Đề tài xây dựng và so sánh hai mạng nơ-ron tích chập, ResNet18 và MobileNetV2, cho bài toán phân "
             "loại ảnh vệ tinh trên bộ dữ liệu EuroSAT, trong học phần Học máy và Ứng dụng. Theo yêu cầu của học phần, cả hai mô hình được nhóm tự "
             "xây dựng và huấn luyện từ đầu, không dùng trọng số huấn luyện sẵn. Ngoài bộ dữ liệu có sẵn, nhóm tự "
             "thu thập thêm 456 ảnh vệ tinh Sentinel-2 tại Việt Nam để kiểm tra mô hình có dùng được ngoài châu Âu "
             "hay không.")
    doc.para("Báo cáo gồm chín chương, theo đúng thứ tự các mục của đề cương: giới thiệu và mục tiêu (chương 1–2), "
             "dữ liệu (chương 3), đầu vào và đầu ra (chương 4), hai mô hình (chương 5), phương pháp thực hiện "
             "(chương 6), các thực nghiệm (chương 7), đánh giá kết quả (chương 8) và sản phẩm demo (chương 9).")
    doc.para("Nhóm xin chân thành cảm ơn giảng viên Phạm Công Thắng đã hướng dẫn và góp ý trong suốt quá trình thực "
             "hiện đề tài.")

    # 1
    doc.h1("CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI")
    doc.h2("1.1. Bài toán")
    doc.para("Đề tài giải bài toán phân loại lớp phủ và mục đích sử dụng đất (Land Use and Land Cover "
             "Classification). Mô hình nhận một ảnh vệ tinh và dự đoán ảnh thuộc nhóm nào trong 10 nhóm của "
             "EuroSAT: đất trồng cây hằng năm, rừng, thảm thực vật thân thảo, đường cao tốc, khu công nghiệp, "
             "đồng cỏ, đất trồng cây lâu năm, khu dân cư, sông, biển và hồ. Đây là bài toán phân loại ảnh đa lớp, "
             "giống CIFAR-10: mỗi ảnh có đúng một nhãn, mô hình phân loại cả ảnh chứ không xác định vị trí từng "
             "vật thể.")
    doc.h2("1.2. Yêu cầu của học phần")
    doc.para("Đề tài tuân theo các yêu cầu sau của học phần, và báo cáo chỉ ra cách đáp ứng từng yêu cầu:")
    doc.table("Yêu cầu của học phần và cách đáp ứng",
              ["Yêu cầu", "Cách đáp ứng trong đề tài", "Mục"],
              [["Kết hợp dữ liệu có sẵn với dữ liệu tự thu thập (tham khảo 200–300 ảnh gốc, tăng cường lên 1.000–2.000 mẫu)",
                "EuroSAT 27.000 ảnh + 456 ảnh Sentinel-2 tự thu thập tại Việt Nam; 8 biến thể xoay/lật mỗi ảnh", "3.3, 6.1"],
               ["Ít nhất 2 mô hình, tự xây dựng và tự huấn luyện, không dùng pretrained",
                "ResNet18 (E1) và MobileNetV2 (E2), thêm MobileNetV2 + SE (E3); khởi tạo ngẫu nhiên", "5, 7"],
               ["20 epoch, lưu checkpoint mỗi 2 epoch, có thể train tiếp, lưu riêng checkpoint tốt nhất",
                "Lưu checkpoint mỗi 2 epoch kèm trạng thái để huấn luyện tiếp; lưu riêng checkpoint có val Macro-F1 cao nhất", "6.3"],
               ["Trình bày kết quả thực tế của cả hai mô hình", "Accuracy, Macro-F1, ma trận nhầm lẫn, chi phí tính toán", "8"],
               ["Demo trên Google Colab: nạp trọng số, dự đoán ảnh mới", "[[B bổ sung]]", "9"]],
              [5, 7, 1.2])

    # 2
    doc.h1("CHƯƠNG 2. MỤC TIÊU NGHIÊN CỨU")
    doc.para("Đề tài có ba mục tiêu. Thứ nhất, xây dựng hai mô hình phân loại 10 nhóm ảnh vệ tinh trên cùng một bộ "
             "dữ liệu và cùng quy trình huấn luyện. Thứ hai, tìm hiểu các khối kiến trúc chính: Residual Block và "
             "kết nối tắt của ResNet, tích chập tách biệt theo chiều sâu và Inverted Residual của MobileNetV2. "
             "Thứ ba, đánh giá sự đánh đổi giữa độ chính xác, số tham số và tốc độ suy luận.")
    doc.para("**Câu hỏi nghiên cứu chính:** MobileNetV2 có đạt độ chính xác gần bằng ResNet18 trong khi dùng ít "
             "tài nguyên tính toán hơn hay không? Nhóm bổ sung hai câu hỏi phụ: (1) thêm SE Block vào MobileNetV2 "
             "có cải thiện kết quả không (E3); (2) mô hình học trên ảnh châu Âu có phân loại đúng ảnh Việt Nam không, "
             "và thêm ảnh Việt Nam vào tập huấn luyện có giúp ích không.")

    # 3
    doc.h1("CHƯƠNG 3. BỘ DỮ LIỆU")
    doc.h2("3.1. EuroSAT RGB")
    doc.para("EuroSAT [1] được xây dựng từ ảnh vệ tinh Sentinel-2 chụp tại 34 nước châu Âu. Phiên bản RGB gồm "
             "27.000 ảnh JPEG, kích thước 64 × 64 pixel, 3 kênh màu, chia thành 10 lớp đã gán nhãn. Mỗi pixel ứng "
             "với 10 m trên mặt đất, nên một ảnh phủ khoảng 640 × 640 m. Nhóm dùng bản phát hành trên Hugging Face "
             "(timm/eurosat-rgb), gộp ba tập con có sẵn thành một rồi tự chia lại (mục 3.4).")
    doc.figure("results/figures/class_counts.png", "Số ảnh mỗi lớp: EuroSAT (trái) và dữ liệu tự thu thập tại Việt Nam (phải)")
    doc.para("Các lớp tương đối cân bằng: ít nhất là Pasture (2.000 ảnh), nhiều nhất 3.000 ảnh. Vì vậy nhóm vẫn "
             "báo cáo Macro-F1 bên cạnh Accuracy để lớp nhỏ không bị lấn át (chương 8).")
    doc.h2("3.2. Kiểm tra chất lượng dữ liệu")
    doc.para("Nếu cùng một ảnh xuất hiện ở cả tập train và tập test, kết quả test sẽ cao hơn thực tế. Nhóm kiểm tra "
             "bằng mã băm MD5 của dữ liệu pixel: cả 27.000 ảnh đều khác nhau, "
             "không có ảnh trùng giữa các tập. Kích thước ảnh và số kênh cũng được kiểm tra: tất cả là 64 × 64 × 3.")
    doc.h2("3.3. Dữ liệu tự thu thập tại Việt Nam")
    doc.para("Đề cương ghi nhận rằng kết quả trên EuroSAT chưa chứng minh mô hình dùng được với ảnh Việt Nam. "
             "Để kiểm tra điều này, và để đáp ứng yêu cầu tự thu thập dữ liệu, nhóm viết chương trình "
             "tự động lấy ảnh Sentinel-2 tại Việt Nam cho cả 10 lớp. Ảnh được lấy cùng "
             "vệ tinh, cùng độ phân giải 10 m và cùng kích thước 64 × 64 như EuroSAT, nên dùng chung được với "
             "mô hình.")
    doc.para("**Nguồn ảnh.** Ảnh màu tự nhiên (TCI) Sentinel-2 mức L2A, lấy qua dịch vụ Earth Search của "
             "Element84. Chỉ dùng cảnh chụp mùa khô (11/2023 đến 4/2025) có độ che phủ mây dưới 15%. "
             "456 ảnh cuối cùng đến từ 53 cảnh khác nhau, chụp từ 19/11/2023 đến 28/04/2025.")
    doc.para("**Gán nhãn tự động.** Nhóm không gán nhãn bằng tay từng ảnh mà dùng hai nguồn dữ liệu công khai. "
             "Với 7 lớp, nhóm chọn sẵn các vùng tiêu biểu (ví dụ rừng Cát Tiên, Phong Nha; lúa An Giang, Thái Bình; "
             "cà phê Đắk Lắk; nội thành Hà Nội, TP. Hồ Chí Minh) rồi lấy điểm ngẫu nhiên trong vùng. Với Highway, "
             "River và Industrial, vị trí lấy từ OpenStreetMap (đường cao tốc, sông lớn có tên, khu công nghiệp). "
             "Sau đó mỗi ảnh được đối chiếu với bản đồ lớp phủ ESA WorldCover 2021 (10 m) và chỉ được giữ khi tỷ lệ "
             "lớp phủ khớp với nhãn (Bảng 3.1).")
    doc.table("Điều kiện lớp phủ ESA WorldCover để giữ một ảnh (tỷ lệ diện tích trong ảnh)",
              ["Lớp", "Điều kiện"],
              [["Forest", "cây gỗ ≥ 90%"], ["AnnualCrop", "đất canh tác ≥ 85%"],
               ["PermanentCrop", "canh tác + cây gỗ ≥ 85%, cây gỗ ≤ 85%, xây dựng < 5%"],
               ["Pasture", "đồng cỏ ≥ 50%, xây dựng < 5%"],
               ["HerbaceousVegetation", "đồng cỏ + cây bụi ≥ 60%, xây dựng < 5%"],
               ["Residential", "xây dựng ≥ 60%"], ["Industrial", "xây dựng ≥ 40% (vị trí từ OSM)"],
               ["SeaLake", "mặt nước ≥ 95%"], ["River", "mặt nước 8–70% (vị trí từ OSM)"],
               ["Highway", "mặt nước < 20% (vị trí từ OSM)"]],
              [1, 2.2])
    doc.para("**Lọc ảnh xấu tự động.** Ảnh bị loại nếu có vùng không có dữ liệu, có mây, bóng mây hoặc tuyết theo "
             "lớp phân loại cảnh (SCL) của Sentinel-2 chiếm quá 2%, hoặc bị mờ do sương mù. Sương mù được phát "
             "hiện bằng độ sáng của các pixel tối nhất: ở ảnh trong, phân vị 5% của kênh màu tối nhất khoảng 10–15; "
             "sương mù làm giá trị này tăng lên. Với các lớp thực vật, ảnh có quá 1% pixel trắng sáng (mây nhỏ, cát, "
             "mỏ đá, mái nhà) cũng bị loại. Các ảnh cách nhau ít nhất khoảng 700 m nên không chồng lên nhau.")
    doc.para("**Kiểm tra thủ công.** Nhóm xem lại từng ảnh qua bảng ảnh thu nhỏ của mỗi lớp, qua hai vòng thu thập. "
             "63 ảnh bị loại: nhiều nhất là HerbaceousVegetation (28 ảnh lẫn mây, nhà, đường, cát), Forest (10 ảnh "
             "có sương mù hoặc vùng chặt phá), Highway (10 ảnh là đường cao tốc đang thi công hoặc chưa có trên ảnh, "
             "vì dữ liệu OpenStreetMap mới hơn ảnh vệ tinh) và River (6 ảnh là hồ chứa, đập hoặc bờ biển). Vị trí "
             "các ảnh bị loại được ghi lại để không bị lấy lại ở các lần thu thập sau.")
    doc.para("**Kết quả.** Bộ dữ liệu Việt Nam có 456 ảnh (Hình 3.1, phải). Tám lớp có 44–50 ảnh. Pasture chỉ có "
             "17 ảnh: Việt Nam có rất ít đồng cỏ chăn nuôi, và WorldCover không phân biệt đồng cỏ chăn nuôi với đồng "
             "cỏ tự nhiên. Đây là giới hạn thật của dữ liệu, được tính đến khi đánh giá. Hình 3.2 cho thấy các ảnh "
             "trải khắp cả nước, từ Lào Cai đến đồng bằng sông Cửu Long.")
    doc.figure("results/vietnam_map.png", "Vị trí 456 ảnh tự thu thập, tô màu theo lớp", width=11)
    doc.figure("results/figures/samples.png", "Ảnh mẫu mỗi lớp: hai hàng trên từ EuroSAT, hai hàng dưới từ Việt Nam", width=16)
    doc.para("Hình 3.3 cho thấy hai nguồn ảnh khác nhau rõ về màu. Ảnh EuroSAT ngả xanh lam và mờ hơn, ảnh Việt Nam "
             "tối và tương phản hơn. Nguyên nhân là EuroSAT được tạo từ ảnh mức L1C (đo ở đỉnh khí quyển, còn lớp "
             "tán xạ của khí quyển), còn ảnh Việt Nam là mức L2A (đã hiệu chỉnh khí quyển). Khác biệt này được đo và "
             "xử lý ở mục 6.2. Cảnh quan cũng khác: ruộng lúa Việt Nam nhỏ và manh mún hơn ruộng châu Âu, nhà ở dày "
             "đặc hơn.")
    doc.h2("3.4. Chia tập train, validation và test")
    doc.para("Dữ liệu EuroSAT được chia phân tầng theo lớp với tỷ lệ 70/15/15, seed 42, ra 18.900 ảnh train, "
             "4.050 ảnh validation và 4.050 ảnh test (Bảng 3.2). Danh sách ảnh của từng tập được lưu trong "
             "một file dùng chung cho cả nhóm, nên mọi mô hình được huấn luyện và chấm điểm trên đúng "
             "cùng các ảnh. Trước khi huấn luyện, chương trình kiểm tra lại số ảnh từng tập và dừng nếu file chia "
             "tập bị thay đổi.")
    counts = {"AnnualCrop": (2100, 450, 450), "Forest": (2100, 450, 450), "HerbaceousVegetation": (2100, 450, 450),
              "Highway": (1750, 375, 375), "Industrial": (1750, 375, 375), "Pasture": (1400, 300, 300),
              "PermanentCrop": (1750, 375, 375), "Residential": (2100, 450, 450), "River": (1750, 375, 375),
              "SeaLake": (2100, 450, 450)}
    vn = {"AnnualCrop": (23, 7, 20), "Forest": (23, 7, 20), "HerbaceousVegetation": (20, 6, 18),
          "Highway": (21, 7, 18), "Industrial": (22, 8, 20), "Pasture": (8, 2, 7), "PermanentCrop": (22, 8, 20),
          "Residential": (22, 8, 20), "River": (22, 7, 20), "SeaLake": (22, 8, 20)}
    fmtn = lambda n: f"{n:,}".replace(",", ".")
    rows = [[c] + [fmtn(x) for x in counts[c]] + [str(x) for x in vn[c]] for c in counts]
    rows.append(["**Tổng**", "**18.900**", "**4.050**", "**4.050**", "**205**", "**68**", "**183**"])
    doc.table("Số ảnh mỗi tập theo lớp",
              ["Lớp", "EuroSAT train", "val", "test", "Việt Nam train", "val", "test"], rows,
              [3.2, 1.3, 1, 1, 1.3, 1, 1])
    doc.para("Ảnh Việt Nam được chia riêng, cũng phân tầng theo lớp với seed 42, nhưng theo tỷ lệ 45/15/40. Tập test "
             "Việt Nam được giữ lớn (183 ảnh) vì đây là phép đo chính về khả năng dùng được ở Việt Nam: với 183 ảnh, "
             "khoảng tin cậy 95% của accuracy rộng khoảng ±6 điểm phần trăm, còn nếu chỉ có 70 ảnh thì khoảng ±11 "
             "điểm. Việc chia tập được làm **trước** khi tăng cường dữ liệu, nên các biến thể xoay/lật của một ảnh "
             "test không bao giờ lọt vào tập train.")

    # 4
    doc.h1("CHƯƠNG 4. ĐẦU VÀO VÀ ĐẦU RA")
    doc.h2("4.1. Đầu vào")
    doc.para("Mỗi mẫu là một ảnh RGB 64 × 64 pixel. Ảnh được phóng lên 128 × 128 (mục 6.1) và biểu diễn thành tensor "
             "kích thước (3, 128, 128) trong PyTorch. Mô hình nhận cả một batch, ví dụ batch 64 ảnh là tensor "
             "(64, 3, 128, 128). Phóng to ảnh không tạo thêm chi tiết thật; nó chỉ cho các lớp tích chập đầu tiên "
             "nhiều điểm ảnh hơn để làm việc trước khi ảnh bị thu nhỏ dần trong mạng.")
    doc.h2("4.2. Đầu ra")
    doc.para("Mô hình trả về 10 số thực (logits), mỗi số ứng với một lớp. Hàm Softmax chuyển logits thành xác suất "
             "có tổng bằng 1, và lớp có xác suất cao nhất là nhãn dự đoán. Khi huấn luyện, logits được đưa thẳng "
             "vào hàm mất mát CrossEntropyLoss. Khi đánh giá, nhãn dự đoán được so với nhãn thật của ảnh test để "
             "tính các chỉ số ở chương 8. Chương trình đánh giá lưu lại cho từng ảnh test: nhãn thật, nhãn dự đoán "
             "và xác suất của nhãn dự đoán, dùng cho phân tích lỗi và kiểm định "
             "thống kê.")

    # 5
    doc.h1("CHƯƠNG 5. HAI MÔ HÌNH ĐƯỢC LỰA CHỌN")
    doc.h2("5.1. ResNet18")
    doc.para("[[Phần lý thuyết của B: Residual Block, kết nối tắt ReLU(F(x) + x), cấu hình ResNet18, thay lớp "
             "Fully Connected cuối bằng Linear 10 đầu ra, cách tự xây dựng và khởi tạo.]]")
    doc.para("Số liệu đo được: ResNet18 với 10 đầu ra có 11.181.642 tham số, file checkpoint 44,8 MB, và cần khoảng "
             "592 triệu phép nhân–cộng (MACs) cho một ảnh 128 × 128.")
    doc.h2("5.2. MobileNetV2")
    doc.para("MobileNetV2 [3] dùng tích chập tách biệt theo chiều sâu (depthwise separable): một tích chập 3 × 3 "
             "lọc riêng từng kênh, rồi một tích chập 1 × 1 trộn các kênh. Với kernel 3 × 3, cách này cần khoảng 8–9 "
             "lần ít phép tính hơn tích chập thường. Mỗi khối Inverted Residual mở rộng số kênh bằng tích chập 1 × 1, "
             "lọc bằng depthwise 3 × 3, rồi chiếu về ít kênh bằng tích chập 1 × 1 không có hàm kích hoạt (linear "
             "bottleneck). Kết nối tắt chỉ dùng khi stride bằng 1 và số kênh vào bằng số kênh ra.")
    doc.para("Mô hình được tự cài đặt bằng các lớp cơ bản của PyTorch và được kiểm thử "
             "so với bản tham chiếu: cùng cấu trúc, cùng đầu ra khi chép cùng trọng số. Với 10 đầu ra, mô hình có "
             "2.236.682 tham số (bằng 1/5 ResNet18), file checkpoint 9,2 MB và khoảng 98 triệu MACs cho một ảnh "
             "128 × 128 (bằng 1/6 ResNet18). [[C bổ sung phần lý thuyết đầy đủ từ docs/report_C.md, mục 1.]]")

    # 6
    doc.h1("CHƯƠNG 6. PHƯƠNG PHÁP THỰC HIỆN")
    doc.h2("6.1. Tiền xử lý và tăng cường dữ liệu")
    doc.para("Mọi ảnh được phóng lên 128 × 128, chuyển thành tensor giá trị 0–1 và chuẩn hóa theo trung bình và độ "
             "lệch chuẩn của ImageNet. Đây chỉ là hai bộ hằng số để đưa giá trị pixel về quanh 0, không liên quan "
             "đến trọng số huấn luyện sẵn.")
    doc.para("Chỉ tập train được tăng cường: lật ngang, lật dọc và xoay ngẫu nhiên 0°, 90°, 180° hoặc 270°. Ảnh vệ "
             "tinh chụp thẳng từ trên xuống không có chiều “lên trên” cố định, nên mọi phép xoay và lật đều cho ảnh "
             "hợp lệ, cùng nhãn. Tổ hợp các phép này cho 8 biến thể khác nhau của mỗi ảnh. Với 205 ảnh Việt Nam "
             "trong tập train, số mẫu sau tăng cường là 205 × 8 = 1.640, trong khoảng 1.000–2.000 mẫu mà học phần "
             "đề xuất. Các biến thể được tạo ngẫu nhiên ở mỗi epoch thay vì lưu thành file. Tập validation và test "
             "không được tăng cường.")
    doc.para("Nhóm không dùng thay đổi màu ngẫu nhiên (color jitter), vì màu là thông tin phân biệt lớp: màu nước "
             "phân biệt sông với đường, màu thực vật phân biệt rừng với ruộng. Thay vào đó, khác biệt màu có hệ thống "
             "giữa hai nguồn ảnh được xử lý bằng khớp màu (mục 6.2).")
    doc.h2("6.2. Khớp màu ảnh Việt Nam với EuroSAT")
    doc.para("Như mục 3.3 đã nêu, ảnh Việt Nam tối hơn ảnh EuroSAT. Đo trên tập train, trung bình các kênh R, G, B "
             "của EuroSAT là (87,7; 96,9; 103,9), của ảnh Việt Nam là (68,1; 72,1; 53,0). Kênh xanh lam của ảnh Việt "
             "Nam chỉ bằng khoảng một nửa, đúng như dự đoán: lớp tán xạ của khí quyển, chủ yếu ở bước sóng xanh lam, "
             "đã bị loại khi hiệu chỉnh L2A. Nếu không xử lý, mô hình có thể học “ảnh tối là ảnh Việt Nam” thay vì "
             "học hình dạng của lớp phủ.")
    doc.para("Phép khớp màu đưa từng kênh của ảnh Việt Nam về cùng trung bình và độ lệch chuẩn với EuroSAT: "
             "x' = (x − μ_VN) / σ_VN × σ_EU + μ_EU. Thống kê được tính trên toàn bộ ảnh train (không tính riêng "
             "từng ảnh), nên khác biệt màu giữa các lớp vẫn được giữ. Thống kê chỉ lấy từ tập train để không dùng "
             "thông tin của tập test. Hình 6.1 minh họa kết quả. Thực nghiệm ở mục 7.2 kiểm tra phép khớp màu có giúp "
             "ích hay không.")
    doc.figure("results/figures/color_match.png", "Khớp màu: ảnh Việt Nam gốc (trên), sau khớp màu (giữa) và ảnh EuroSAT cùng lớp (dưới)", width=11)
    doc.h2("6.3. Huấn luyện")
    doc.para("Cả nhóm dùng chung một chương trình huấn luyện nhận tên mô hình làm tham số và một "
             "file cấu hình chung, nên các thực "
             "nghiệm chỉ khác nhau đúng ở mô hình.")
    doc.table("Cấu hình huấn luyện chung",
              ["Thành phần", "Giá trị"],
              [["Khởi tạo", "Ngẫu nhiên (He), huấn luyện từ đầu, không dùng pretrained"],
               ["Hàm mất mát", "CrossEntropyLoss"],
               ["Tối ưu", "AdamW, learning rate 0,0003, weight decay 0,0001, không đổi"],
               ["Batch size, số epoch", "64, 20 epoch"],
               ["Seed", "42 (Python, NumPy, PyTorch, thứ tự DataLoader)"],
               ["Checkpoint", "Lưu mỗi 2 epoch; lưu riêng checkpoint có val Macro-F1 cao nhất"],
               ["Huấn luyện tiếp", "Nạp lại mô hình, optimizer, lịch sử và trạng thái ngẫu nhiên"],
               ["Đánh giá test", "Một lần, bằng checkpoint tốt nhất, sau khi đã chốt cấu hình"]],
              [1, 2.6])
    doc.para("Checkpoint định kỳ lưu đủ trạng thái để train tiếp đúng như chưa bị ngắt: trọng số, trạng thái optimizer, "
             "lịch sử loss và trạng thái của các bộ sinh số ngẫu nhiên. Điều này cần thiết khi phiên huấn luyện "
             "bị ngắt giữa chừng. Nhóm đã kiểm tra: một lượt bị ngắt ở epoch 3 rồi "
             "chạy tiếp cho kết quả trùng khớp với lượt chạy liền mạch. Checkpoint tốt nhất được chọn "
             "theo Macro-F1 trên tập validation; tập test không được dùng cho bất kỳ lựa chọn nào trong quá trình "
             "huấn luyện.")
    # 7
    doc.h1("CHƯƠNG 7. HƯỚNG CẢI TIẾN VÀ THỰC NGHIỆM")
    doc.h2("7.1. Thực nghiệm mô hình E1, E2, E3")
    doc.table("Các thực nghiệm mô hình",
              ["Mã", "Mô hình", "Mục đích"],
              [["E1", "ResNet18", "Mô hình tham chiếu kiến trúc residual"],
               ["E2", "MobileNetV2", "Mô hình tham chiếu hiệu quả tính toán"],
               ["E3", "MobileNetV2 + SE (features.11–17, r = 16)", "Kiểm tra tác dụng của SE so với E2"]],
              [0.6, 2.2, 3])
    doc.para("E3 thêm Squeeze-and-Excitation [4] vào bảy khối sâu nhất của MobileNetV2, thêm 493.752 tham số "
             "(+22,1%). SE được khởi tạo gần như phép đồng nhất và các tầng chung của E2, E3 có cùng trọng số ban "
             "đầu, nên chênh lệch kết quả chỉ đến từ SE. [[C bổ sung chi tiết từ docs/report_C.md, mục 2–3.]]")
    doc.h2("7.2. Thực nghiệm dữ liệu Việt Nam")
    doc.para("Ba thực nghiệm dùng cùng mô hình MobileNetV2 và cùng cấu hình, chỉ khác dữ liệu huấn luyện. Cả ba được "
             "chấm trên cùng tập test EuroSAT và cùng tập test Việt Nam.")
    doc.table("Các thực nghiệm dữ liệu",
              ["Mã", "Dữ liệu huấn luyện", "Khớp màu"],
              [["D1", "Chỉ EuroSAT", "Không"],
               ["D2", "EuroSAT + 205 ảnh Việt Nam", "Không"],
               ["D3", "EuroSAT + 205 ảnh Việt Nam", "Có"]],
              [0.6, 3, 1.2])
    doc.para("D1 trả lời mô hình học ở châu Âu có dùng được ở Việt Nam không. D2 so với D1 cho biết thêm một ít ảnh "
             "Việt Nam có giúp ích không. D3 so với D2 cho biết khớp màu có giúp ích không.")

    # 8
    doc.h1("CHƯƠNG 8. ĐÁNH GIÁ KẾT QUẢ")
    doc.h2("8.1. Các chỉ số đánh giá")
    doc.para("Accuracy là tỷ lệ ảnh được phân loại đúng. Với mỗi lớp, Precision là tỷ lệ dự đoán đúng trong các ảnh "
             "mô hình gán vào lớp đó, Recall là tỷ lệ ảnh của lớp đó được tìm ra, và F1 là trung bình điều hòa của "
             "hai chỉ số này. Macro-F1 là trung bình F1 của 10 lớp, coi mọi lớp quan trọng như nhau. Ma trận nhầm lẫn "
             "cho biết lớp nào bị nhầm với lớp nào. Biểu đồ loss của train và validation qua các epoch cho biết mô "
             "hình có bị quá khớp không.")
    doc.para("Tập test EuroSAT có 4.050 ảnh, nên mỗi ảnh ứng với khoảng 0,025 điểm phần trăm accuracy. Để biết chênh "
             "lệch giữa hai mô hình có thật hay chỉ do ngẫu nhiên, nhóm dùng hai công cụ: khoảng tin "
             "cậy 95% bằng bootstrap (lấy mẫu lại tập test 2.000 lần) và kiểm định McNemar, chỉ dựa trên các ảnh mà "
             "đúng một trong hai mô hình đoán đúng.")
    doc.h2("8.2. So sánh ResNet18 (E1) và MobileNetV2 (E2)")
    doc.table("Kết quả trên tập test EuroSAT (4.050 ảnh)",
              ["Mô hình", "Accuracy", "Macro-F1", "Epoch tốt nhất", "Khoảng tin cậy 95%"],
              [["E1 – ResNet18", get("resnet18_eu", "by_source", "eurosat", "accuracy"),
                get("resnet18_eu", "by_source", "eurosat", "macro_f1", fmt=num),
                get("resnet18_eu", "best_epoch", fmt=str), "[[chờ]]"],
               ["E2 – MobileNetV2", "94,96%", "0,9481", "20", "[[chờ]]"]],
              [2.6, 1.2, 1.2, 1.2, 1.8])
    doc.para("[[Nhận xét sau khi có kết quả E1: chênh lệch accuracy, kiểm định McNemar, lớp nào mỗi mô hình làm "
             "tốt hơn. Chèn ma trận nhầm lẫn và biểu đồ loss của hai mô hình.]]")
    doc.h2("8.3. So sánh MobileNetV2 (E2) và MobileNetV2 + SE (E3)")
    doc.table("Kết quả E2 và E3 trên tập test EuroSAT",
              ["Thực nghiệm", "Accuracy", "Macro-F1", "Số tham số", "ms/ảnh (batch 1)"],
              [["E2 – MobileNetV2", "94,96%", "0,9481", "2.236.682", "5,85"],
               ["E3 – MobileNetV2 + SE", "94,25%", "0,9409", "2.730.434", "9,31"],
               ["Chênh lệch", "−0,71 điểm", "−0,0072", "+22,1%", "+59%"]],
              [2.6, 1.2, 1.2, 1.4, 1.4])
    doc.para("Trong thiết lập này SE không cải thiện kết quả: E3 thấp hơn E2 0,71 điểm phần trăm, nằm trong mức dao "
             "động thống kê (khoảng ±0,7 điểm với 4.050 ảnh), trong khi tăng 22% tham số và chậm hơn 59% khi suy "
             "luận từng ảnh. Lỗi của cả hai mô hình tập trung ở nhóm thực vật – nông nghiệp (PermanentCrop, "
             "HerbaceousVegetation, AnnualCrop, Pasture) và các vật thể dạng dải hẹp (River, Highway).")
    doc.h2("8.4. Khả năng dùng trên ảnh Việt Nam")
    doc.table("Kết quả thực nghiệm dữ liệu (MobileNetV2, cùng cấu hình)",
              ["Thực nghiệm", "Acc. EuroSAT", "Acc. Việt Nam", "Macro-F1 Việt Nam"],
              [[f"D{i} – {name}", get(run, "by_source", "eurosat", "accuracy"),
                get(run, "by_source", "vietnam", "accuracy"), get(run, "by_source", "vietnam", "macro_f1", fmt=num)]
               for i, (run, name) in enumerate([(eu, "chỉ EuroSAT"), (euvn, "+ Việt Nam"),
                                                (cm, "+ Việt Nam, khớp màu")], 1)],
              [2.6, 1.3, 1.3, 1.5])
    doc.para("[[Nhận xét sau khi có kết quả: mức giảm accuracy khi chuyển từ châu Âu sang Việt Nam; tác dụng của "
             "205 ảnh Việt Nam và của khớp màu; lớp nào khó nhất ở Việt Nam. Lưu ý tập test Việt Nam nhỏ (183 ảnh, "
             "khoảng tin cậy khoảng ±6 điểm) và Pasture chỉ có 7 ảnh test.]]")
    doc.h2("8.5. Chi phí tính toán")
    doc.para("Hai mô hình được đo trên cùng một máy, cùng ảnh 128 × 128: chạy "
             "khởi động trước, rồi lấy trung vị của nhiều lần đo, có đồng bộ thiết bị trước khi bấm giờ.")
    doc.table("Số tham số, kích thước và thời gian suy luận (ảnh 128 × 128)",
              ["Chỉ số", "ResNet18", "MobileNetV2", "Tỷ lệ"],
              [["Số tham số", "11.181.642", "2.236.682", "5,0 ×"],
               ["File checkpoint", "44,81 MB", "9,19 MB", "4,9 ×"],
               ["MACs / ảnh", "592 triệu", "98 triệu", "6,1 ×"],
               ["GPU, batch 64, ms/ảnh", "0,571", "0,558", "1,0 ×"],
               ["GPU, batch 1, ms", "1,72", "3,58", "0,5 ×"],
               ["CPU, batch 64, ms/ảnh", "5,39", "16,06", "0,3 ×"],
               ["CPU, batch 1, ms", "3,66", "12,67", "0,3 ×"]],
              [2.6, 1.3, 1.3, 1])
    doc.para("MobileNetV2 nhỏ hơn 5 lần và cần ít hơn 6 lần phép tính, nhưng **không chạy nhanh hơn** trên máy thử: "
             "trên GPU nhanh ngang nhau khi chạy batch, chậm hơn 2 lần khi chạy từng ảnh, và chậm hơn 3 lần trên CPU. "
             "Nguyên nhân là tích chập depthwise có rất ít phép tính trên mỗi byte dữ liệu đọc từ bộ nhớ, nên tốc độ "
             "bị giới hạn bởi băng thông bộ nhớ chứ không bởi số phép tính. MobileNetV2 cũng có nhiều lớp hơn "
             "(khoảng 52 lớp tích chập so với 20), nên tốn nhiều chi phí gọi phép toán hơn khi chạy từng ảnh. Lợi thế "
             "của MobileNetV2 là dung lượng và số phép tính, phát huy trên thiết bị di động có thư viện tối ưu cho "
             "depthwise; trên GPU và CPU thông thường với PyTorch, ít MACs không đồng nghĩa với chạy nhanh hơn.")
    doc.h2("8.6. Phân tích lỗi")
    doc.para("Nhóm hiển thị các ảnh test bị phân loại sai theo từng cặp nhầm lẫn thường gặp "
             "nhất, kèm xác suất mô hình gán cho nhãn sai. Nhiều ảnh bị nhầm thật sự khó, ngay cả với người: ảnh "
             "Industrial có cả nhà máy và đường cao tốc, ảnh Pasture và HerbaceousVegetation gần như giống hệt nhau "
             "ở độ phân giải 10 m. [[Chèn hình lỗi của E1 và E2 trên ảnh EuroSAT và ảnh Việt Nam, "
             "kèm nhận xét của B.]]")

    # 9
    doc.h1("CHƯƠNG 9. ỨNG DỤNG VÀ SẢN PHẨM DEMO")
    doc.para("[[Phần của B: notebook demo trên Google Colab nạp checkpoint tốt nhất của hai mô hình từ Google Drive, "
             "nhận một ảnh mới (ví dụ ảnh Sentinel-2 tại Việt Nam), hiển thị nhãn, xác suất và thời gian suy luận "
             "của cả hai mô hình. Kèm ảnh chụp màn hình kết quả.]]")

    doc.h1("KẾT LUẬN")
    doc.para("Nhóm đã xây dựng một quy trình dùng chung cho dữ liệu, huấn luyện và đánh giá; tự cài đặt và huấn luyện "
             "từ đầu ResNet18 và MobileNetV2; tự thu thập 456 ảnh Sentinel-2 tại Việt Nam với quy trình gán nhãn và "
             "lọc ảnh có thể lặp lại. MobileNetV2 nhỏ hơn ResNet18 5 lần và cần ít hơn 6 lần phép tính, nhưng không "
             "chạy nhanh hơn trên GPU và CPU thông thường. [[Bổ sung câu trả lời cho câu hỏi nghiên cứu khi có kết "
             "quả E1, và kết luận về ảnh Việt Nam.]]")
    doc.para("**Hạn chế.** Mỗi thực nghiệm chỉ chạy một seed. Dữ liệu Việt Nam còn nhỏ, đặc biệt Pasture chỉ có 17 "
             "ảnh. Nhãn ảnh Việt Nam dựa trên bản đồ WorldCover và vị trí OpenStreetMap, đã được kiểm tra thủ công "
             "nhưng vẫn có thể còn sai. Ảnh chỉ dùng 3 kênh màu, trong khi Sentinel-2 có 13 kênh, gồm kênh cận hồng "
             "ngoại giúp phân biệt thực vật. **Hướng phát triển:** chạy nhiều seed, thu thập thêm ảnh Việt Nam (nhất "
             "là Pasture), dùng thêm các kênh phổ khác.")

    doc.h1("TÀI LIỆU THAM KHẢO")
    for ref in [
        "[1] P. Helber, B. Bischke, A. Dengel, D. Borth. EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. IEEE JSTARS, 2019. https://arxiv.org/abs/1709.00029",
        "[2] K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016. https://arxiv.org/abs/1512.03385",
        "[3] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR, 2018. https://arxiv.org/abs/1801.04381",
        "[4] J. Hu, L. Shen, G. Sun. Squeeze-and-Excitation Networks. CVPR, 2018. https://arxiv.org/abs/1709.01507",
        "[5] D. Zanaga và cộng sự. ESA WorldCover 10 m 2021 v200. 2022. https://doi.org/10.5281/zenodo.7254221",
        "[6] Element84. Earth Search STAC API (Sentinel-2 L2A). https://earth-search.aws.element84.com/v1",
        "[7] OpenStreetMap contributors. Dữ liệu truy vấn qua Overpass API. https://www.openstreetmap.org",
        "[8] Q. McNemar. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 1947.",
    ]:
        p = doc.para(ref)
        p.paragraph_format.first_line_indent = Cm(0)
        p.alignment = 0

    doc.h1("PHỤ LỤC A. PHÂN CÔNG VÀ HƯỚNG DẪN CHẠY")
    doc.h2("A.1. Phân công thành viên")
    doc.table("Phân công công việc",
              ["Thành viên", "Công việc", "Mục báo cáo"],
              [["Huỳnh Bá Khang (A)", "Dữ liệu EuroSAT và Việt Nam, chia tập, tiền xử lý, chương trình huấn luyện và "
                "đánh giá chung, đo chi phí tính toán, kiểm định thống kê, thực nghiệm dữ liệu D1–D3", "3, 4, 6, 8"],
               ["[[B]]", "Lý thuyết ResNet18, huấn luyện E1, phân tích lỗi, demo", "5.1, 8.6, 9"],
               ["[[C]]", "Lý thuyết MobileNetV2 và SE, tự cài đặt MobileNetV2, huấn luyện E2, E3", "5.2, 7.1"]],
              [1.4, 4, 1])
    doc.h2("A.2. Hướng dẫn chạy")
    for line in ["pip install -r requirements.txt",
                 "python -m src.train --model mobilenetv2            (huấn luyện; thêm --resume để train tiếp)",
                 "python -m src.evaluate --model mobilenetv2         (đánh giá trên tập test)",
                 "python -m src.compare                              (khoảng tin cậy và McNemar)",
                 "python -m src.benchmark                            (chi phí tính toán)",
                 "python scripts/crawl_vietnam.py --per-class 50     (thu thập lại ảnh Việt Nam)"]:
        p = doc.para(line)
        p.paragraph_format.first_line_indent = Cm(0)
        p.alignment = 0
        for r in p.runs:
            r.font.name = "Consolas"
            r.font.size = Pt(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    doc = Doc(args.template)
    doc.set_cover({"LẬP TRÌNH DI ĐỘNG": "HỌC MÁY VÀ ỨNG DỤNG",
                   "ENGMATE – ỨNG DỤNG ANDROID": "PHÂN LOẠI ẢNH VỆ TINH EUROSAT",
                   "HỖ TRỢ TỰ HỌC TIẾNG ANH": "BẰNG RESNET18 VÀ MOBILENETV2",
                   "Giảng viên hướng dẫn: TS. Lê Minh Trí": "Giảng viên hướng dẫn: Phạm Công Thắng"},
                  [["[Thành viên B]", "[MSSV]", "[Nhóm]"],
                   ["Huỳnh Bá Khang", "123220107", "[Nhóm]"],
                   ["[Thành viên C]", "[MSSV]", "[Nhóm]"]])
    doc.reset_toc()
    write(doc)
    doc.save(args.out)
    filled = [k for k, v in R.items() if v]
    print(f"Saved {args.out} | results filled from: {filled or 'none yet'}")


if __name__ == "__main__":
    main()
