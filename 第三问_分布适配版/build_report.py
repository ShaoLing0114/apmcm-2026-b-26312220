"""将本次实际计算结果写成报告，生成 PDF 与可编辑正文。"""
from pathlib import Path
import json, html
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
import pymupdf

HERE=Path(__file__).resolve().parent
OUT=HERE/'结果'
FONT='C:/Windows/Fonts/msyh.ttc'
pdfmetrics.registerFont(TTFont('Chinese',FONT))
plt.rcParams['font.family']=FontProperties(fname=FONT).get_name()
plt.rcParams['axes.unicode_minus']=False

def table_md(headers,rows):
    return '\n'.join(['\t'.join(headers)]+['\t'.join(map(str,r)) for r in rows])

def main():
    from report_content_ten import build_pages
    pages=build_pages(HERE)
    body=ParagraphStyle('body',fontName='Chinese',fontSize=10.3,leading=17,spaceAfter=9,wordWrap='CJK')
    title=ParagraphStyle('title',parent=body,fontSize=19,leading=26,spaceAfter=18,textColor=colors.HexColor('#17394e'))
    heading=ParagraphStyle('heading',parent=body,fontSize=12,leading=20,spaceBefore=7,spaceAfter=8)
    small=ParagraphStyle('small',parent=body,fontSize=9,leading=14)
    flow=[];md=[]
    for idx,(name,blocks) in enumerate(pages):
        if idx: flow.append(PageBreak())
        flow.append(Paragraph(name,title));md.append(name+'\n')
        for kind,value in blocks:
            if kind in ('p','h','code'):
                flow.append(Paragraph(html.escape(value),heading if kind=='h' else body))
                md.append(value+'\n')
            elif kind=='table':
                headers,rows=value
                t=Table([[Paragraph(html.escape(str(c)),small) for c in r] for r in [headers]+rows],colWidths=[460/len(headers)]*len(headers),repeatRows=1)
                t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9f0f4')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('BOTTOMPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#7894a6')),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#d5dfe5'))]))
                flow.extend([t,Spacer(1,10)]);md.append(table_md(headers,rows)+'\n')
            else:
                filename,w,h=value;flow.append(Image(str(OUT/filename),width=w,height=h))
                md.append(f'图件见结果/{filename}\n')
    (HERE/'第三问分布差异与模型适配报告.txt').write_text('\n'.join(md),encoding='utf-8')
    def footer(canvas,doc):
        canvas.setFont('Chinese',8);canvas.setFillColor(colors.HexColor('#70818e'))
        canvas.drawString(48,27,'第三问相似炉选参预测');canvas.drawRightString(547,27,str(doc.page))
    pdf=HERE/'第三问分布差异与模型适配报告.pdf'
    tmp=pdf.with_name(pdf.stem+'.tmp.pdf')
    SimpleDocTemplate(str(tmp),pagesize=(595.28,841.89),leftMargin=58,rightMargin=58,topMargin=44,bottomMargin=44).build(flow,onFirstPage=footer,onLaterPages=footer)
    try:
        tmp.replace(pdf)
    except PermissionError:
        raise SystemExit(f'{pdf.name} 正在被其他程序打开，关闭后重试；本次结果已写入 {tmp.name}')
    check=HERE/'文档检查';check.mkdir(exist_ok=True)
    doc=pymupdf.open(pdf)
    for i,page in enumerate(doc):
        page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(check/f'page_{i+1}.png')
    (check/'提取文本.txt').write_text('\n'.join(p.get_text() for p in doc),encoding='utf-8')
    print(f'报告已生成，共 {len(doc)} 页')

if __name__=='__main__':main()
