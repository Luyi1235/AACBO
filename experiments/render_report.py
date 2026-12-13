from base64 import b64encode
from pathlib import Path
import markdown

root = Path(__file__).resolve().parents[1]
body = markdown.markdown((root/"AACBO_阶段研究报告.md").read_text(encoding="utf-8"),extensions=["tables"])
image = b64encode((root/"results/evidence.png").read_bytes()).decode("ascii")
body = body.replace("results/evidence.png","data:image/png;base64,"+image)
body = body.replace("<table>",'<div class="scroll"><table>').replace("</table>","</table></div>")
assert body.count("<table>")==3 and "data:image/png;base64," in body
html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AACBO 阶段研究报告</title><style>
body{margin:0 auto;max-width:1030px;padding:32px 5% 64px;color:#233240;
font:16px/1.85 "Microsoft YaHei",sans-serif;border-top:6px solid #116e66}
h1,h2{line-height:1.4;color:#143c44}h1{margin-bottom:0}h1+p{color:#57706d;margin-top:6px}
h2{margin:2em 0 .6em;font-size:21px;border-bottom:1px solid #bed1d0;padding-bottom:.5em}
strong{color:#095e55}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;
font-variant-numeric:tabular-nums}th,td{padding:8px 10px;border-bottom:1px solid #d6dedc;vertical-align:top}
th{background:#e5f1ef;text-align:left}tr:nth-child(even){background:#f6f8f8}
td:first-child{min-width:95px}img{width:100%;height:auto}code{overflow-wrap:anywhere}
@media print{body{font-size:10pt;padding:0}table{font-size:8pt}.scroll{overflow:visible}
h2{break-after:avoid}tr,img{break-inside:avoid}}
</style><main>""" + body + "</main></html>"
out = root/"AACBO_阶段研究报告.html"
out.write_text(html,encoding="utf-8")
print(out)
