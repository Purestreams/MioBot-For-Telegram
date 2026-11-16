#!/usr/bin/env python3
"""
Prescription Generator - Generate prescription PDF from JSON input

Usage:
    python3 prescription_generator.py input.json [output.pdf]
    
If output.pdf is not specified, it defaults to 'prescription.pdf'
"""
import asyncio
import json
import os
import re
import sys
import tempfile
import shutil
from contextlib import closing
from datetime import datetime
from pathlib import Path
import random
import logging
from typing import Optional

from app.ai_model import chat_completion

try:
    import pypdfium2 as pdfium
except ImportError:  # pragma: no cover - optional dependency lookup
    pdfium = None
async def _latex_resource_exists(resource: str) -> bool:
    """Check whether a LaTeX resource can be located via kpsewhich."""
    try:
        process = await asyncio.create_subprocess_exec(
            'kpsewhich',
            resource,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        logger.warning("kpsewhich not found; skipping LaTeX dependency check for %s", resource)
        return True  # assume available so existing behaviour continues

    stdout_bytes, stderr_bytes = await process.communicate()

    if process.returncode != 0:
        stderr_text = stderr_bytes.decode('utf-8', 'ignore').strip()
        if stderr_text:
            logger.debug("kpsewhich error for %s: %s", resource, stderr_text)
        return False

    return bool(stdout_bytes.decode('utf-8', 'ignore').strip())

logger = logging.getLogger(__name__)


class MedRenderError(RuntimeError):
    """Raised when prescription data cannot be rendered into an image."""


_LATEX_TEXT_REPLACEMENTS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _latex_text(value) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return "".join(_LATEX_TEXT_REPLACEMENTS.get(char, char) for char in text)


def _barcode_text(value) -> str:
    text = "" if value is None else str(value)
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text)
    return cleaned or "0000000000"

def generate_macro_tex(data):
    """Generate macro.tex content from JSON data"""
    patient = data.get('patient', {})
    date_info = patient.get('date', {})
    doctor = data.get('doctor', {})
    
    # Use current date if not specified
    now = datetime.now()
    year = date_info.get('year') or str(now.year)
    month = date_info.get('month') or str(now.month)
    day = date_info.get('day') or str(now.day)
    patient_id = _barcode_text(patient.get('id', ''))
    
    macro_content = f"""% User Defined Values

\\newcommand{{\\textHospitalName}}{{{_latex_text(data.get('hospital_name', '深圳市罗湖区人民医院'))}}}
\\newcommand{{\\textPatientName}}{{{_latex_text(patient.get('name', ''))}}}
\\newcommand{{\\textPatientGender}}{{{_latex_text(patient.get('gender', '女'))}}}
\\newcommand{{\\textPatientAge}}{{{_latex_text(patient.get('age', ''))}}}
\\newcommand{{\\textPatientDep}}{{{_latex_text(patient.get('department', ''))}}}
\\newcommand{{\\textPatientID}}{{{patient_id}}}
\\newcommand{{\\textPatientFeeType}}{{{_latex_text(patient.get('fee_type', '自费'))}}}
\\newcommand{{\\textPatientDateYear}}{{{_latex_text(year)}}}
\\newcommand{{\\textPatientDateMonth}}{{{_latex_text(month)}}}
\\newcommand{{\\textPatientDateDay}}{{{_latex_text(day)}}}
\\newcommand{{\\textPatientDiag}}{{{_latex_text(patient.get('diagnosis', ''))}}}
\\newcommand{{\\textDoctorName}}{{{_latex_text(doctor.get('name', ''))}}}
\\newcommand{{\\textFee}}{{{_latex_text(doctor.get('fee', ''))}}}
\\newcommand{{\\catagory}}{{{_latex_text(patient.get('catagory', '普通'))}}}


% Warning: Set this value to blank may be criminal in some countries and regions.
\\newcommand{{\\textWatermark}}{{{_latex_text(data.get('watermark', 'test'))}}}

% End

\\newcommand{{\\styleNormalText}}{{\\songti \\fontsize{{15}}{{15}} \\selectfont }}
\\newcommand{{\\blockUnderlinedText}}[1]
    {{\\uline{{\\space\\space #1 \\space\\space}}}}
\\newcommand{{\\blockRSign}}
    {{{{\\bfseries \\sffamily \\fontsize{{40}}{{40}} \\selectfont \\; R.}}}}
\\newcommand{{\\blockMedicine}}[4]{{
    {{
        \\LARGE #1
        \\hfill
        \\large #2
        \\hfill
    }}
    \\\\
    \\hspace*{{1cm}}
    {{
        \\large 用法: #3
    }}
    \\\\
    \\hspace*{{1cm}}
    {{
        \\large 单价：#4
    }}
}}"""
    return macro_content


def generate_medicine_tex(data):
    """Generate medicine.tex content from JSON data"""
    medicines = data.get('medicines', [])
    
    medicine_blocks = []
    for med in medicines:
        name = _latex_text(med.get('name', ''))
        quantity = _latex_text(med.get('quantity', ''))
        usage = _latex_text(med.get('usage', ''))
        price = _latex_text(med.get('price', ''))
        
        block = f"""\\blockMedicine{{
    {name} % 药品名称
}}
{{
    {quantity} % 药品数量
}}
{{
    {usage} % 药品用法
}}
{{
    {price} % 药品单价
}}"""
        medicine_blocks.append(block)
    
    return '\n\n'.join(medicine_blocks)



def generate_main_tex():
    """Generate main.tex content - static structure"""
    main_content = r"""\documentclass{article}
\usepackage{fontspec}
\usepackage{xeCJK}
\usepackage{setspace}
\usepackage{pst-barcode}
\usepackage{tikz}
\usepackage{dashrule}
\usepackage[normalem]{ulem}
\usepackage[paperwidth=14.5cm,paperheight=21cm]{geometry}
\setCJKmainfont{FandolSong-Regular.otf}
\setCJKsansfont{FandolHei-Regular.otf}
\newCJKfontfamily\songti{FandolSong-Regular.otf}
\newCJKfontfamily\heiti{FandolHei-Regular.otf}
\newgeometry{top=1cm,bottom=0.5cm,left=1.5cm,right=1.5cm}
\setlength\parindent{0pt}
\begin{document}
\include{macro.tex}
\pagenumbering{gobble}

\begin{center}
    \LARGE \heiti \textHospitalName
    \\
    \Huge \heiti 处 \space 方 \space 笺
\end{center}

\vspace{0.5cm}

{
    \begin{spacing}{1.8}
    \styleNormalText
    姓 \space 名：\blockUnderlinedText{\textPatientName}
    \hfill
    性 \space 别：\blockUnderlinedText{\textPatientGender}
    \hfill
    年 \space 龄：\blockUnderlinedText{\textPatientAge}
    \hfill
    科 \space 室：\blockUnderlinedText{\textPatientDep}
    \\
    门诊号：\blockUnderlinedText{\textPatientID}
    \hfill
    费 \space 别：\blockUnderlinedText{\textPatientFeeType}
    \hfill
    主治医生： \blockUnderlinedText{孙致连}
    \\
    电话： \blockUnderlinedText{176****3888}
    \hfill
    日期：
    \blockUnderlinedText{\textPatientDateYear} 年
    \blockUnderlinedText{\textPatientDateMonth} 月
    \blockUnderlinedText{\textPatientDateDay} 日
    \\
    临床诊断及证型：\space \textPatientDiag 
    \end{spacing}
}

\vspace{0.5cm}
\hrule

\centerline{
\begin{minipage}{0.9\linewidth}
\vspace{0.5cm}
\blockRSign
\vspace{0.8cm}
\include{medicine.tex}
\hdashrule{\linewidth}{1pt}{5pt}
\begin{center}
    \Large (以下空白)
\end{center}
\end{minipage}
}

\vspace*{\fill}

\hrule
\vspace{0.5cm}

\styleNormalText
医 \space 师：\blockUnderlinedText{\qquad\textDoctorName\qquad}
\hfill
金 \space 额：
\blockUnderlinedText{\qquad\textFee\qquad}
\\
药师（审核、校对、发药）：\blockUnderlinedText{\qquad\qquad}
\hfill
药师/士（调配）：\blockUnderlinedText{\qquad\qquad}

\vspace{0.5cm}

\begin{minipage}{0.8\linewidth}
\begin{spacing}{1}
    温馨提示：
    \begin{enumerate}
        \itemsep0em 
        \item 处方开具当日有效；
        \item 取药时请仔细核对清单，点齐药品；
        \item 依《医疗机构药事管理规定》，为保障患者用药安全，除药品质量原因外，药品一经发出，不得退换；
        \item 本人已如实详细告知/询问新冠病毒感染相关流行病学史；
    \end{enumerate}
    \begin{flushright}
        领药窗口请看收费凭条/短信/微信公众号！
        \\
        支付宝，微信（仅限自费和普通医保） 可扫码缴费
    \end{flushright}
\end{spacing}
\end{minipage}

\begin{tikzpicture}[remember picture,overlay]
    \node[xshift=-4cm,yshift=-2cm] at (current page.north east){
        \LARGE \heiti \fbox {\catagory}
    };
    \node[xshift=2cm,yshift=-3cm] at (current page.north west){
        \psbarcode{* \textPatientID *}{includetext width=2 height=0.5 textsize=15 textgaps=2}{code128}
    };
    \node[xshift=-4cm,yshift=1cm] at (current page.south east){
        \psbarcode{https://nat.szlhyy.com.cn/nginx/lhyywebhospital/push/payOrder}{includetext width=1 height=1}{qrcode}
    };
    \node[xshift=6.5cm,yshift=8cm] at (current page.south west){
        \includegraphics[width=4cm,angle=6]{data/sign.png}
    };
\end{tikzpicture}

\pagenumbering{gobble}
\end{document}"""
    # replace the placeholder numeric ID in the LaTeX with the generated random_ID
    random_ID = random.randint(100000000, 999999999)
    main_content = main_content.replace("11451419", str(random_ID))
    return main_content


async def _write_text_async(path: Path, content: str) -> None:
    await asyncio.to_thread(path.write_text, content, encoding='utf-8')


async def _copy_async(src: Path, dst: Path) -> None:
    await asyncio.to_thread(shutil.copy, src, dst)


async def _copytree_async(src: Path, dst: Path) -> None:
    await asyncio.to_thread(shutil.copytree, src, dst)


async def _ensure_dir_async(path: Path) -> None:
    await asyncio.to_thread(path.mkdir, parents=True, exist_ok=True)


async def generate_pdf(json_input, output_pdf=None):
    """
    Generate a prescription PDF from JSON input
    
    Args:
        json_file: Path to input JSON file
        output_pdf: Path to output PDF file (default: prescription.pdf)
    
    Returns:
        True if successful, False otherwise
    """
    data = json_input

    if output_pdf is None:
        time = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_pdf = f'output/prescription_{time}.pdf'

    output_path = Path(output_pdf)
    script_dir = Path(__file__).parent.absolute()
    images_dir = script_dir / 'data'

    if not images_dir.exists():
        logger.warning("images directory not found at %s", images_dir)
        logger.warning("The PDF generation may fail if images are required.")

    required_latex_resources = (
        'fontspec.sty',
        'xeCJK.sty',
        'pst-barcode.sty',
        'FandolSong-Regular.otf',
        'FandolHei-Regular.otf',
    )
    missing_latex_resources = [
        resource for resource in required_latex_resources
        if not await _latex_resource_exists(resource)
    ]
    if missing_latex_resources:
        logger.error(
            "Required LaTeX resources not found: %s. Install a TeX Live distribution with Chinese and barcode support.",
            ", ".join(missing_latex_resources),
        )
        return False

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)

        macro_content = generate_macro_tex(data)
        medicine_content = generate_medicine_tex(data)
        main_content = generate_main_tex()

        await asyncio.gather(
            _write_text_async(tmpdir_path / 'macro.tex', macro_content),
            _write_text_async(tmpdir_path / 'medicine.tex', medicine_content),
            _write_text_async(tmpdir_path / 'main.tex', main_content)
        )

        if images_dir.exists():
            await _copytree_async(images_dir, tmpdir_path / 'data')

        try:
            last_stdout = ''
            last_stderr = ''
            for i in range(2):
                try:
                    process = await asyncio.create_subprocess_exec(
                        'xelatex', '-interaction=nonstopmode', 'main.tex',
                        cwd=str(tmpdir_path),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE
                    )
                except FileNotFoundError:
                    logger.error("xelatex not found. Please install TeX Live or similar LaTeX distribution.")
                    logger.info("On Ubuntu/Debian: sudo apt-get install texlive-xetex texlive-latex-extra")
                    return False

                try:
                    stdout_bytes, stderr_bytes = await asyncio.wait_for(process.communicate(), timeout=60)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.communicate()
                    logger.error("LaTeX compilation timed out")
                    return False

                last_stdout = stdout_bytes.decode('utf-8', 'ignore')
                last_stderr = stderr_bytes.decode('utf-8', 'ignore')

                if process.returncode != 0 and i == 1:
                    logger.error("Error compiling LaTeX:")
                    if last_stdout:
                        logger.error(last_stdout)
                    if last_stderr:
                        logger.error(last_stderr)
                    return False

            src_pdf = tmpdir_path / 'main.pdf'
            if src_pdf.exists():
                await _ensure_dir_async(output_path.parent)
                await _copy_async(src_pdf, output_path)
                logger.info("PDF generated successfully: %s", output_path)
                return output_path

            logger.error("PDF file was not generated")
            if last_stdout:
                logger.error(last_stdout)
            if last_stderr:
                logger.error(last_stderr)
            return False

        except Exception as e:
            logger.error("Error during compilation: %s", e)
            return False

sample_input = {
    "hospital_name": "深圳市罗湖区人民医院",
    "patient": {
        "name": "王小美",
        "gender": "女",
        "age": "22岁",
        "catagory": "普通",
        "department": "精神科综合门诊",
        "id": "000114514",
        "fee_type": "自费",
        "date": {
            "year": "2025",
            "month": "10",
            "day": "11"
        },
        "diagnosis": "焦虑状态, 抑郁状态"
    },
    "medicines": [
        {
            "name": "盐酸氟西汀胶囊 20mg",
            "quantity": "2 盒",
            "usage": "\\quad 20mg \\quad 口服 \\quad 每日一次 \\quad 14天",
            "price": "80.50 元"
        },
    ],
    "doctor": {
        "name": "孙致连",
        "fee": "161.00 元"
    },
    "watermark": ""
}

async def generate_med(
    prompt: str,
    *,
    model: Optional[str] = None,
) -> dict:
    """Use the configured LLM to turn a natural-language brief into prescription JSON for ``generate_pdf``."""

    schema_template = """
Return a JSON object that strictly follows this schema:
{
    "hospital_name": "string",
    "patient": {
        "name": "string",
        "gender": "string",
        "age": "string",
        "department": "string",
        "id": "string",
        "fee_type": "string",
        "date": {
            "year": "string",
            "month": "string",
            "day": "string"
        },
        "diagnosis": "string"
    },
    "medicines": [
        {
            "name": "string",
            "quantity": "string",
            "usage": "string",
            "price": "string"
        }
    ],
    "doctor": {
        "name": "string",
        "fee": "string"
    },
    "watermark": "string"
}

Rules:
- Always include every field shown above.
- Use empty strings when the prompt does not supply a value.
- Use empty strings for each medicine price when the prompt omits it.
- Output must be valid JSON with double-quoted keys and string values.
- Represent numbers as strings (e.g., "30.00 元").
- The ``medicines`` array must contain at least one entry; synthesize reasonable defaults if necessary.
- If the prompt omits department, use "精神科综合门诊".
- If the prompt omits patient ID, generate a random 10-digit string.
- If the prompt omits fee type, use "自费".
- If the prompt omits the date, default to year "2025", month "10", and day "11".
- Keep the doctor name exactly "孙致连" unless explicitly overridden.
- Use an empty string for the watermark unless the prompt provides a value.
- Do not add extra fields or commentary.
- If not enough information is provided, synthesize reasonable defaults to complete the JSON.
- If hospital name is missing, use "北京大学第三医院".
- If department is missing, write a appropriate default value from medicines and diagnosis contents.
- If diagnosis is missing, synthesize a reasonable diagnosis based on the medicines listed.
- If medicines are missing, synthesize at least one medicine with reasonable diagnosis.
- The catagory field can be "普通", "毒麻", "儿少".
- doctor.fee is required, 总价 of all medicines prices.

Sample real JSON:
"""



    schema_instructions = f"{schema_template}{str(sample_input)}\nUser prompt: {prompt}"
    completion = await chat_completion(
        messages=[
            {
                "role": "system",
                "content": "You are a meticulous medical scribe who outputs structured prescription JSON.",
            },
            {"role": "user", "content": schema_instructions},
        ],
        response_format={"type": "json_object"},
        model=model,
    )

    content = completion.content.strip()

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model returned invalid JSON: {content}") from exc

    required_top_level = {"hospital_name", "patient", "medicines", "doctor", "watermark"}
    missing = required_top_level.difference(payload.keys())
    if missing:
        raise ValueError(f"Model response missing fields: {sorted(missing)}")

    patient = payload.get("patient")
    if not isinstance(patient, dict):
        raise ValueError("Model response must include a patient object")

    doctor = payload.get("doctor")
    if not isinstance(doctor, dict):
        raise ValueError("Model response must include a doctor object")

    medicines = payload.get("medicines")
    if not isinstance(medicines, list) or not medicines:
        raise ValueError("Model response must include at least one medicine entry")

    if not all(isinstance(item, dict) for item in medicines):
        raise ValueError("Each medicine entry must be a JSON object")

    patient.setdefault("department", "精神科综合门诊")

    patient_id = patient.get("id")
    if not patient_id:
        patient["id"] = "".join(random.choices("0123456789", k=10))

    patient.setdefault("fee_type", "自费")

    default_date = {"year": "2025", "month": "10", "day": "11"}
    date_info = patient.get("date")
    if not isinstance(date_info, dict):
        patient["date"] = default_date.copy()
    else:
        for key, value in default_date.items():
            if not date_info.get(key):
                date_info[key] = value

    doctor.setdefault("name", "孙致连")
    doctor.setdefault("fee", "")

    payload.setdefault("watermark", "")

    for med in medicines:
        med.setdefault("name", "")
        med.setdefault("quantity", "")
        med.setdefault("usage", "")
        med.setdefault("price", "")

    return payload




async def generate_jpg(pdf_path, jpg_output=None, *, quality=30, ppi=150):
    """Generate a JPG from the first page of the given PDF using pypdfium2."""
    src_path = Path(pdf_path)
    if not src_path.exists():
        logger.error("Source PDF not found at %s", src_path)
        return False

    if jpg_output is None:
        jpg_output = src_path.with_suffix('.jpg')

    if quality <= 0 or quality > 100:
        logger.error("Quality must be within 1-100")
        return False

    if ppi <= 0:
        logger.error("ppi must be positive")
        return False

    output_path = Path(jpg_output)
    await _ensure_dir_async(output_path.parent)

    if pdfium is None:
        logger.error("Python package 'pypdfium2' is required for JPG generation. Install it with 'pip install pypdfium2'.")
        return False

    async def _render_first_page() -> bool:
        def _render() -> bool:
            try:
                with closing(pdfium.PdfDocument(str(src_path))) as doc, closing(doc.get_page(0)) as page:
                    scale = max(ppi / 72, 1)
                    with closing(page.render(scale=scale)) as bitmap:
                        image = bitmap.to_pil().convert('RGB')
                        image.save(output_path, format='JPEG', quality=quality, optimize=True, dpi=(ppi, ppi))
                return True
            except Exception as exc:  # pragma: no cover - error path logging
                logger.error("Error converting PDF to JPG: %s", exc)
                return False

        return await asyncio.to_thread(_render)

    success = await _render_first_page()
    if not success:
        return False

    logger.info("JPG generated successfully: %s", output_path)

    # Delete the PDF after successful JPG generation when paths differ
    if src_path != output_path:
        try:
            src_path.unlink()
            logger.info("Deleted temporary PDF file: %s", src_path)
        except Exception as e:
            logger.warning("Could not delete temporary PDF file: %s", e)

    return output_path

# Legacy alias for compatibility
generate_jpg_med = generate_jpg


# directly create jpg from JSON by calling generate_pdf and generate_jpg
async def generate_jpg_from_med_json(
        json_input,
        output_jpg,
        *,
        raise_on_failure: bool = False,
    ):
    if output_jpg is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_jpg = Path("output") / f"prescription_{timestamp}.jpg"
    with tempfile.TemporaryDirectory(prefix="miobot-med-") as tmpdir:
        pdf_path = await generate_pdf(json_input, Path(tmpdir) / "prescription.pdf")
        if not pdf_path:
            if raise_on_failure:
                raise MedRenderError(
                    "PDF generation failed. Check that xelatex, xeCJK, pst-barcode, Fandol fonts, and the MED fields are valid."
                )
            return False
        jpg_path = await generate_jpg(pdf_path, output_jpg)
        if not jpg_path and raise_on_failure:
            raise MedRenderError("JPG conversion failed. Check that pypdfium2 is installed and the output path is writable.")
        return jpg_path

    


async def main():
    """Main entry point"""
    output_pdf = None  # or specify a path like 'output.pdf'

    data = sample_input  # or load from a JSON file

    pdf_path = await generate_pdf(data, output_pdf)
    if not pdf_path:
        return 1

    success = await generate_jpg(pdf_path)
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
