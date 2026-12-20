"""Run with the project venv. See docs/assets/README.md. Only uses a loopback app."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ASSETS = Path(__file__).resolve().parent
ROOT = ASSETS.parents[1]
STILLS = ASSETS / "screenshots"
OUT = ASSETS / "demo"
CACHE = ROOT / ".local" / "demo-capture"
for folder in (CACHE,STILLS,OUT):
    folder.mkdir(exist_ok=True,parents=True)
os.chdir(ROOT)

# Presentation only. Never change app values, replies, charts or data.
CSS = """
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], [data-testid="stElementToolbar"], .modebar, #MainMenu,
[data-testid="stAppDeployButton"], [data-testid="stToolbarActions"], footer {display:none!important}
[data-testid="stMainBlockContainer"] {padding:2rem 5rem 2rem!important;max-width:1640px!important}
[data-testid="stMain"] {scrollbar-width:none}
[data-testid="stMain"]::-webkit-scrollbar {display:none}
[data-testid="stVerticalBlock"] {gap:.7rem}
[data-testid="stForm"] {background:white}
[data-testid="stHeadingWithActionElements"] a {opacity:0!important}
"""
NAMES = {"search":"01-smart-search","answer":"02-shopping-assistant","compare":"03-product-comparison",
         "evaluation":"04-evaluation-dashboard","architecture":"05-architecture","german":"06-german-search",
         "trace":"07-tool-calling"}


def capture(p, url, reuse_chat=False):
    if urlparse(url).hostname not in ("127.0.0.1","localhost"):
        raise ValueError("Only a local ShopSense session is supported")
    p.set_default_timeout(25000)
    p.goto(url)
    def role(kind,name):
        return p.get_by_role(kind,name=name,exact=True)
    main=p.locator('[data-testid="stMain"]')
    panel=p.locator('[role="tabpanel"]:visible').first
    def settled():
        p.wait_for_timeout(450)
        p.locator('[data-testid="stStatusWidget"]:visible').first.wait_for(state="hidden",timeout=120000)
        p.wait_for_function("() => document.fonts.status==='loaded'")
        p.wait_for_timeout(350)
        if p.locator('[data-testid="stException"]:visible').count():
            raise RuntimeError("Streamlit raised an exception")
    def tab(name):
        role("tab",name).click()
        main.evaluate("el=>el.scrollTop=0")
        settled()
    def ready(chart=False,images=False):
        if chart:
            panel.locator(".js-plotly-plot .main-svg").first.wait_for()
            p.wait_for_function("""() => [...document.querySelectorAll('.js-plotly-plot')].filter(e=>e.clientHeight)
                .every(e=>e.querySelector('.main-svg .barlayer path') && e.querySelector('.gtitle'))""")
        if images:
            panel.locator("img").first.wait_for(state="attached")
            p.wait_for_function("""() => [...document.querySelectorAll('[role=tabpanel] img')]
                .filter(i=>i.clientHeight && i.getBoundingClientRect().top<innerHeight && i.getBoundingClientRect().bottom>0)
                .every(i=>i.complete && i.naturalWidth>0)""",timeout=35000)
        p.wait_for_timeout(280)
    def shot(key,rest=True):
        if rest:
            p.mouse.move(8,8)
            p.wait_for_timeout(250)
        buf=p.screenshot(animations="disabled",caret="hide",type="png")
        (CACHE/(key+".png")).write_bytes(buf)
        if key in NAMES:
            (STILLS/(NAMES[key]+".png")).write_bytes(buf)
        print(key,flush=True)
    def type_text(field,text,prefix):
        field.fill("")
        for i in range(1,9):
            field.press_sequentially(text[len(text)*(i-1)//8:len(text)*i//8])
            shot(prefix+str(i),False)
    def results():
        panel.get_by_text(re.compile("^Source · ")).first.wait_for(timeout=150000)
        settled()
        ready(images=True)
    def scroll_to(el,top=120):
        delta=el.bounding_box()["y"]-top
        main.evaluate("(el,d)=>el.scrollTop+=d",delta)
        p.wait_for_timeout(300)
    def wait_text(text):
        panel.get_by_text(text,exact=True).first.wait_for(timeout=100000)
    try:
        submit=role("button","Search catalog")
        submit.wait_for(timeout=60000)
        p.add_style_tag(content=CSS)
        settled()
        shot("home")
        query=role("textbox","Product or need")
        type_text(query,"wireless headphones","english")
        role("spinbutton","Max USD").fill("50")
        role("spinbutton","Min reviews").fill("20")
        slider=p.get_by_role("slider",name=re.compile("^Min stars")).first
        slider.focus()
        slider.press("End")
        for _ in range(10):slider.press("ArrowLeft")
        assert slider.input_value()=="4"
        submit.hover()
        shot("filters",False)
        submit.click()
        results()
        shot("search")
        for i in range(1,13):
            main.evaluate("(el,y)=>el.scrollTop=y",round(560*(1-__import__("math").cos(i*3.14159265/12))/2))
            shot("scroll"+str(i),False)
        ready(images=True)
        shot("results")
        main.evaluate("e=>e.scrollTop=0")
        type_text(query,"Kabellose Kopfhörer","de")
        category=role("combobox","Category")
        category.fill("Headphones")
        role("option","Headphones & Earbuds").click()
        method=role("combobox","Retrieval")
        method.click()
        role("option","dense").wait_for()
        shot("methods")
        role("option","dense").click()
        old=panel.get_by_text(re.compile("^Source · ")).first.inner_text()
        submit.click()
        p.wait_for_function("""old=>{const panel=document.querySelector('[role=tabpanel]:not([hidden])');
            const first=panel?.innerText.match(/Source · [A-Z0-9]{10}/);
            return first && !old.includes(first[0]) && !panel.innerText.includes('Ranking eligible');}""",arg=old,timeout=160000)
        results()
        assert method.input_value()=="dense"
        shot("german")
        main.evaluate("el=>el.scrollTop=455")
        ready(images=True)
        shot("german-results")
        if not reuse_chat:
            tab("AI Shopping Assistant")
            explain=role("checkbox","Explain verified advantages")
            explain.press("Space")
            assert explain.is_checked()
            settled()
            field=role("textbox","Describe a product, budget or preference")
            def send(prompt,prefix,n):
                type_text(field,prompt,prefix)
                field.press("Enter")
                for attempt in range(2):
                    try:
                        panel.get_by_text(re.compile("^Catalog tools")).nth(n-1).wait_for(timeout=85000)
                        break
                    except Exception:
                        if not attempt and "rate limit" in panel.inner_text().lower():
                            time.sleep(65)
                            field.fill(prompt)
                            field.press("Enter")
                        else:raise
                settled()
                answers=panel.locator('[data-testid="stChatMessage"]')
                urls=answers.last.locator('a[href^="https://www.amazon.com/dp/"]').evaluate_all("els=>els.map(e=>e.href)")
                return list(dict.fromkeys(u.split("/")[-1] for u in urls))
            ids=send("Find two wireless headphones under $50 with at least 4 stars. Which costs less?","ask",1)
            assert len(ids)>=2 and all(re.fullmatch("[A-Z0-9]{10}",a) for a in ids)
            main.evaluate("e=>e.scrollTop=0")
            shot("answer")
            reply=send("Compare the first two results using compare_products. Which has the higher star rating?","follow",2)
            assert reply and set(reply)<=set(ids[:2]) and "compare_products" in panel.inner_text()
            chosen=ids[:2]
            messages=panel.locator('[data-testid="stChatMessage"]')
            scroll_to(messages.nth(2),300)
            shot("followup")
            panel.get_by_text("Source citations",exact=True).last.click()
            scroll_to(messages.nth(2),165)
            shot("trace")
            (CACHE/"selected.json").write_text(json.dumps(chosen))
        else:
            chosen=json.loads((CACHE/"selected.json").read_text())
        tab("Product Comparison")
        combo=role("combobox","Select results or enter ASINs")
        for idx,a in enumerate(chosen[:2]):
            combo.fill(a)
            combo.press("Enter")
            combo.press("Escape")
            panel.get_by_text("Compare up to four products",exact=True).click()
            settled()
            if idx==0:shot("first")
        ready(chart=True,images=True)
        shot("compare")
        tab("Evaluation Dashboard")
        ready(chart=True)
        shot("evaluation")
        main.evaluate("e=>e.scrollTop=620")
        ready(chart=True)
        shot("costs")
        tab("How It Works")
        ready(chart=True)
        shot("architecture")
    except Exception:
        p.screenshot(path=str(CACHE/"debug.png"))
        raise


def record(args):
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel=args.channel or None,headless=True)
        try:
            page=browser.new_page(viewport={"width":1920,"height":1080},device_scale_factor=1,
                                  color_scheme="light",locale="en-US",reduced_motion="reduce")
            capture(page,args.url,args.reuse_chat)
        finally:
            browser.close()


def render():
    import io
    import imageio_ffmpeg
    ff=shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    fonts=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    font=ImageFont.truetype(str(fonts/"seguisb.ttf"),33)
    label=ImageFont.truetype(str(fonts/"seguisb.ttf"),26)
    chapters=[
        ("SHOPSENSE AI","Explore the Amazon 2023 product catalogue."),
        ("SMART SEARCH","Find wireless headphones up to $50 with at least 20 reviews."),
        ("GERMAN SEARCH","Search in German with multilingual embeddings and a category filter."),
        ("ASSISTANT","Ask for two options under $50 rated at least four stars."),
        ("FOLLOW-UP","Compare the first two results from the conversation."),
        ("SOURCES","Inspect the tool calls and cited product listings."),
        ("COMPARISON","Compare historical prices and star ratings side by side."),
        ("EVALUATION","Check median and 95th-percentile retrieval times."),
        ("ARCHITECTURE","See how ShopSense retrieves and ranks products."),
    ]
    def screen(key,c):
        with Image.open(CACHE/(key+".png")) as im:
            frame=Image.new("RGB",(1920,1080),"#fafbf9")
            frame.paste(im.resize((1728,972),Image.Resampling.LANCZOS),(96,0))
        draw=ImageDraw.Draw(frame)
        draw.rectangle((0,972,1920,1080),fill="#0b302e")
        draw.rectangle((0,972,1920*(c+1)//9,976),fill="#57d8ae")
        title,caption=chapters[c]
        if key=="costs":caption="Review index build time and storage for each method."
        draw.text((100,1026),f"{c+1:02}   {title}",fill="#87e6c6",font=label,anchor="lm")
        draw.line((412,1002,412,1050),fill="#58817c",width=2)
        draw.text((454,1026),caption,fill="white",font=font,anchor="lm")
        return frame

    timeline=[]
    def hold(key,c,n,fade=8):
        timeline.append((key,c,n,fade))
    def steps(prefix,c,n,count=8):
        for i in range(1,count+1):hold(prefix+str(i),c,n,0)
    hold("home",0,72)
    steps("english",1,4)
    hold("filters",1,48,4)
    hold("search",1,64)
    steps("scroll",1,2,12)
    hold("results",1,42,0)
    steps("de",2,4)
    hold("methods",2,32,4)
    hold("german",2,82)
    hold("german-results",2,42)
    steps("ask",3,6)
    hold("ask8",3,22,0)
    hold("answer",3,108)
    steps("follow",4,6)
    hold("follow8",4,24,0)
    hold("followup",4,86)
    hold("trace",5,103)
    hold("first",6,30)
    hold("compare",6,108)
    hold("evaluation",7,96)
    hold("costs",7,63)
    hold("architecture",8,115)
    frames=sum(t[2] for t in timeline)
    print(frames/24,"seconds",flush=True)
    assert 45*24<=frames<=60*24
    mp4=OUT/"shopsense-demo.mp4"
    gif=OUT/"shopsense-preview.gif"
    cmd=[ff,"-v","error","-y","-f","image2pipe","-framerate","24","-c:v","png",
         "-threads","3","-i","pipe:0","-an","-c:v","libx264","-threads","5","-crf","16",
         "-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(mp4)]
    def encode(im):
        buf=io.BytesIO()
        im.save(buf,"PNG",compress_level=1)
        return buf.getvalue()
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        last=None
        for key,c,n,fade in timeline:
            img=screen(key,c)
            if last is None:fade=0
            for i in range(1,fade+1):
                t=i/(fade+1)
                proc.stdin.write(encode(Image.blend(last,img,t*t*(3-2*t))))
            data=encode(img)
            for _ in range(n-fade):proc.stdin.write(data)
            last=img
        proc.stdin.close()
        if proc.wait():raise RuntimeError("H.264 encoding failed")
    clips=[("home",0,800),("english4",1,200),("english8",1,300),("filters",1,700),
           ("search",1,1500),("german",2,1500),("ask8",3,700),("answer",3,1500),
           ("trace",5,1500),("compare",6,1600),("evaluation",7,1400),("architecture",8,1300)]
    images=[screen(k,c).resize((960,540),Image.Resampling.LANCZOS).quantize(256) for k,c,_ in clips]
    images[0].save(gif,save_all=True,append_images=images[1:],duration=[n for _,_,n in clips],loop=0)
    for path in (mp4,gif):
        subprocess.run([ff,"-v","error","-xerror","-i",str(path),"-f","null","-"],check=True)
    print("Decoded both exports successfully")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--url",default="http://127.0.0.1:8517")
    cli.add_argument("--channel",default="chrome")
    cli.add_argument("--reuse-chat",action="store_true")
    cli.add_argument("--render-only",action="store_true")
    cli.add_argument("--capture-only",action="store_true")
    args=cli.parse_args()
    if not args.render_only:record(args)
    if not args.capture_only:render()
