"""Build an editable academic Word report with native tables and linked footnotes."""
from pathlib import Path
import re,zipfile
from lxml import etree as ET
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
P=Path(__file__).resolve().parent
D=Document();sec=D.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
for name in ('Normal','Title','Subtitle','Heading 1','Heading 2','Caption'):
 s=D.styles[name];s.font.name='Times New Roman';s.font.color.rgb=RGBColor(0,0,0)
 s.paragraph_format.line_spacing=1.1;s.paragraph_format.space_after=Pt(6)
# Explicitly remove template theme fonts and decorative paragraph borders.
for style in D.styles:
 for border in list(style.element.iter(qn('w:pBdr'))): border.getparent().remove(border)
 for rf in style.element.iter(qn('w:rFonts')):
  for attr in list(rf.attrib):
   if attr.endswith('Theme'):del rf.attrib[attr]
for name in ('Normal','Title','Subtitle','Heading 1','Heading 2','Caption'):
 rf=D.styles[name].element.get_or_add_rPr().find(qn('w:rFonts'))
 if rf is not None:
  for key in ('ascii','hAnsi','eastAsia','cs'):rf.set(qn('w:'+key),'Times New Roman')
D.styles['Normal'].font.size=Pt(12)
for name,size in [('Title',18),('Heading 1',15),('Heading 2',13),('Caption',10)]:D.styles[name].font.size=Pt(size)
for name in ('Heading 1','Heading 2'):
 D.styles[name].font.bold=True;D.styles[name].paragraph_format.space_before=Pt(12);D.styles[name].paragraph_format.keep_with_next=True
footer=sec.footer.paragraphs[0];footer.alignment=2
r=footer.add_run();f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');r._r.addnext(f)
notes=[]
def text(p,s):
 s=s.replace('`','')
 pos=0
 for m in re.finditer(r'\[([^]]+)\]\((https?://[^)]+)\)',s):
  p.add_run(s[pos:m.start()]);p.add_run(m[1]);n=len(notes)+1
  p.add_run(f'[[FN{n}]]');notes.append((m[1],m[2]));pos=m.end()
 p.add_run(s[pos:])
def image(name,caption):
 p=D.add_paragraph();p.paragraph_format.keep_with_next=True
 p.add_run().add_picture(str(P/'figures'/name),width=Inches(6.45))
 D.add_paragraph(caption,'Caption')
lines=(P/'report.md').read_text().splitlines();i=0
while i<len(lines):
 line=lines[i]
 if not line.strip():i+=1;continue
 if line.startswith('|'):
  block=[]
  while i<len(lines) and lines[i].startswith('|'):block.append(lines[i]);i+=1
  rows=[[c.strip() for c in l.strip('|').split('|')] for l in block if not re.match(r'^\|\s*-',l)]
  table=D.add_table(rows=1,cols=len(rows[0]));table.style='Light Shading Accent 1'
  # Remove template accent colors; keep a restrained black/gray table.
  table.style='Table Grid'
  for ri,row in enumerate(rows):
   cells=table.rows[0].cells if ri==0 else table.add_row().cells
   for cell,value in zip(cells,row):
    cell.text=value
    for p in cell.paragraphs:
     p.paragraph_format.space_after=Pt(4);p.paragraph_format.space_before=Pt(4)
     for r in p.runs:r.font.size=Pt(10.5);r.bold=ri==0
   trpr=table.rows[ri]._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
   if ri==0:trpr.append(OxmlElement('w:tblHeader'))
  D.add_paragraph()
  continue
 if line.startswith('# '):D.add_paragraph(line[2:],'Title')
 elif line.startswith('## '):
  p=D.add_heading(line[3:],level=1)
  if line.startswith('## 5.'):p.paragraph_format.page_break_before=True
 elif line.startswith('### '):
  p=D.add_heading(line[4:],level=2)
  if line.startswith('### 4.3.'):p.paragraph_format.page_break_before=True
 else:
  p=D.add_paragraph();text(p,line)
  if line.startswith('Nguồn: lịch sử'):image('01_public.png','Hình 1. Public Score của các bản nộp; đây không phải so sánh ablation kiểm soát đầy đủ.')
  if line.startswith('Frozen optimized đạt'):image('02_generalization.png','Hình 2. So sánh từng cặp bổ sung; building/weather trên trục ngang. Thấp hơn tốt hơn.')
  if line.startswith('Frozen thắng 10/10'):image('03_ablation.png','Hình 3. Phân rã mean loss có trọng số trên panel development 10 cặp; các term đã chuẩn hóa.')
 i+=1
out=P/'report.docx';D.save(out)
# Add native footnote parts with hyperlinks. All sources are linked at first substantive use.
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships';PK='http://schemas.openxmlformats.org/package/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types'
with zipfile.ZipFile(out) as z:parts={n:z.read(n) for n in z.namelist()}
doc=ET.fromstring(parts['word/document.xml']);rels=ET.fromstring(parts['word/_rels/document.xml.rels']);cts=ET.fromstring(parts['[Content_Types].xml'])
fn=ET.Element('{%s}footnotes'%W,nsmap={'w':W,'r':R});fr=ET.Element('{%s}Relationships'%PK,nsmap={None:PK})
def tag(parent,name,attrs=None):
 e=ET.SubElement(parent,'{%s}%s'%(W,name))
 for k,v in (attrs or {}).items():e.set('{%s}%s'%(W,k),v)
 return e
for ident,kind in [('-1','separator'),('0','continuationSeparator')]:
 n=tag(fn,'footnote',{'id':ident,'type':kind});tag(tag(tag(n,'p'),'r'),kind)
for n,(title,url) in enumerate(notes,1):
 for t in doc.iter('{%s}t'%W):
  if t.text==f'[[FN{n}]]':
   run=t.getparent();run.remove(t);props=tag(run,'rPr');tag(props,'vertAlign',{'val':'superscript'});tag(run,'footnoteReference',{'id':str(n)});break
 note=tag(fn,'footnote',{'id':str(n)});p=tag(note,'p');pr=tag(p,'pPr');tag(pr,'spacing',{'after':'0','line':'240','lineRule':'auto'})
 def run(parent,txt=None):
  r=tag(parent,'r');pr=tag(r,'rPr');tag(pr,'rFonts',{'ascii':'Times New Roman','hAnsi':'Times New Roman'});tag(pr,'sz',{'val':'20'})
  if txt is not None:
   t=tag(r,'t');t.set('{http://www.w3.org/XML/1998/namespace}space','preserve');t.text=txt
  return r
 tag(run(p),'footnoteRef');run(p,' ')
 link=tag(p,'hyperlink');link.set('{%s}id'%R,f'rId{n}');run(link,title)
 run(p,', nguồn thực nghiệm, truy cập ngày 4 tháng 12 năm 2026.')
 ET.SubElement(fr,'{%s}Relationship'%PK,Id=f'rId{n}',Type=R+'/hyperlink',Target=url,TargetMode='External')
ET.SubElement(rels,'{%s}Relationship'%PK,Id='rIdReportFootnotes',Type=R+'/footnotes',Target='footnotes.xml')
ET.SubElement(cts,'{%s}Override'%CT,PartName='/word/footnotes.xml',ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml')
for key,root in [('word/document.xml',doc),('word/_rels/document.xml.rels',rels),('[Content_Types].xml',cts),('word/footnotes.xml',fn),('word/_rels/footnotes.xml.rels',fr)]:parts[key]=ET.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True)
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)
print(out)
