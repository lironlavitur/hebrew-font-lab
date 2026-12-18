"""Deterministic worksheet extraction. All mappings are read from printed labels."""
import base64, io, json, math, hashlib, re
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from fontTools.fontBuilder import FontBuilder
from fontTools.ttLib import newTable
from fontTools.ttLib.tables import otTables
from fontTools.pens.ttGlyphPen import TTGlyphPen

ROOT = Path(__file__).parent
DEFAULT_MAPS = [list('ץצאחהמםךרפףכדבת'), list('ןוגזינעסטקלש')]
SIZE = 420

def png(a):
    ok, data = cv2.imencode('.png', a)
    return 'data:image/png;base64,' + base64.b64encode(data).decode()

def decode(data):
    raw = base64.b64decode(data.split(',')[-1])
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
    im.thumbnail((2200, 2800))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

def order(p):
    p = np.array(p, np.float32).reshape(4,2)
    s = p.sum(axis=1); d = np.diff(p,axis=1).ravel()
    return np.array([p[s.argmin()],p[d.argmin()],p[s.argmax()],p[d.argmax()]],np.float32)

def warp(im, p, w=SIZE, h=SIZE):
    target = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    return cv2.warpPerspective(im,cv2.getPerspectiveTransform(order(p),target),(w,h),borderValue=(255,255,255))

def detect(im, rows):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    bw=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,12)
    contours,_=cv2.findContours(bw,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    area=im.shape[0]*im.shape[1]; found=[]
    for c in contours:
        a=cv2.contourArea(c)
        if not area*.018<a<area*.15: continue
        p=cv2.approxPolyDP(c,.025*cv2.arcLength(c,True),True)
        if len(p)!=4 or not cv2.isContourConvex(p): continue
        q=order(p); x,y,w,h=cv2.boundingRect(q)
        if not .5<w/h<1.5: continue
        center=q.mean(axis=0)
        if any(np.linalg.norm(center-v.mean(axis=0))<min(w,h)*.2 for v in found): continue
        found.append(q)
    if len(found)!=rows*3:
        raise ValueError(f'זוהו {len(found)} תאים מתוך {rows*3}. סמנו את ארבע פינות רשת התאים בתמונה.')
    found.sort(key=lambda q:q[:,1].mean())
    out=[]
    for r in range(rows): out.extend(sorted(found[r*3:r*3+3],key=lambda q:q[:,0].mean()))
    return out

def extract_cell(cell, threshold=145):
    gray=cv2.cvtColor(cell,cv2.COLOR_BGR2GRAY)
    # Work only inside the frame, below printed labels, above lower frame.
    background=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(101,101)))
    background=cv2.GaussianBlur(background,(31,31),0)
    normalized=cv2.divide(gray,np.maximum(background,1),scale=240)
    binary=np.uint8(normalized<threshold)*255
    binary[:int(SIZE*.15)]=0; binary[int(SIZE*.91):]=0
    binary[:,:int(SIZE*.055)]=0; binary[:,int(SIZE*.945):]=0
    # Opening rejects thin printed rules and pencil while preserving marker overlaps.
    clean=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((7,1),np.uint8))
    clean=cv2.morphologyEx(clean,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(clean)
    kept=np.zeros_like(clean); areas=[]
    for i in range(1,n):
        x,y,w,h,a=stats[i]
        if a>=55 and h>=5 and w>=4 and not (w>h*10 and h<22) and not (y>SIZE*.65 and h<45 and a<500):
            kept[labels==i]=255; areas.append(int(a))
    warnings=[]
    if not areas: warnings.append('לא נמצאה אות — יש לצייר או להעלות צילום אחר')
    if areas and max(areas)<300: warnings.append('ציור קטן מאוד — כדאי לבדוק')
    return kept,warnings

def contours(mask):
    cs,hierarchy=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    if hierarchy is None:return result
    for i,c in enumerate(cs):
        if cv2.contourArea(c)<4: continue
        pts=cv2.approxPolyDP(c,.55,True).reshape(-1,2)
        if len(pts)<3:continue
        depth=0; parent=hierarchy[0][i][3]
        while parent>=0:depth+=1;parent=hierarchy[0][parent][3]
        result.append({'points':pts.tolist(),'hole':bool(depth%2)})
    return result

def process(data):
    mappings=data.get('maps',DEFAULT_MAPS)
    if len(mappings)!=2 or [len(m) for m in mappings]!=[15,12] or set(''.join(''.join(m) for m in mappings))!=set(chr(c) for c in range(0x5d0,0x5eb)):
        raise ValueError('המיפוי חייב להכיל את כל 27 האותיות, פעם אחת בלבד.')
    glyphs=[]; pages=[]
    for pi,src in enumerate(data['images']):
        im=decode(src); rows=5 if pi==0 else 4
        custom=(data.get('corners') or [None,None])[pi]
        if custom:
            h,w=im.shape[:2]; p=np.array(custom,np.float32)*[w,h]
            im=warp(im,p,1260,rows*420)
            quads=[np.float32([[c*420,r*420],[(c+1)*420-1,r*420],[(c+1)*420-1,(r+1)*420-1],[c*420,(r+1)*420-1]]) for r in range(rows) for c in range(3)]
        else: quads=detect(im,rows)
        preview=im.copy() if data.get('includePreviews', True) else None
        for i,q in enumerate(quads):
            if preview is not None: cv2.polylines(preview,[q.astype(np.int32)],True,(50,170,40),3)
            cell=warp(im,q)
            ch=mappings[pi][i]
            # Checked here, while the cell is already in memory, so the child sees a
            # warning on the letter itself during review instead of being refused a
            # font after approving all 27. The child's approval is the real gate.
            check=validate_source_cell(cell)
            glyphs.append({'char':ch,'page':pi,'cell':i,'original':png(cell),'approved':False,'inputError':None if check['valid'] else GUIDE_HINT})
        if preview is not None: pages.append(png(preview))
    return {'glyphs':sorted(glyphs,key=lambda g:ord(g['char'])),'pages':pages}

def validate_approvals(glyphs):
    expected=set(chr(c) for c in range(0x5d0,0x5eb))
    if len(glyphs)!=27 or {g.get('char') for g in glyphs}!=expected:
        raise ValueError('נדרשות כל 27 האותיות במיפוי הנכון')
    if any(g.get('approved') is not True for g in glyphs):
        raise ValueError('יש לאשר כל אחת מ־27 האותיות לפני יצירת הפונט')

# Shown on a worksheet cell during review. The guide rules are an aid, not a rule the
# children had to follow, so this never refuses a letter.
EMPTY_HINT='בתא הזה לא נמצא ציור. ציירו את האות על הבד הלבן — הפונט ייבנה ממה שתציירו.'
GUIDE_HINT='בתא הזה לא זוהו קווי העזר — ייתכן שהצילום חתוך או שהציור מכסה אותם. לא חובה לעבוד לפי הקווים; רק בדקו שהאות נראית שלמה.'

def validate_source_cell(image):
    """Check fixed worksheet guide geometry, not the semantic identity of handwriting."""
    cell=cv2.resize(image,(SIZE,SIZE))
    gray=cv2.cvtColor(cell,cv2.COLOR_BGR2GRAY).astype(np.int16)
    # Thin dark rules differ from nearby rows; broad photographic shadows do not.
    support=np.zeros(SIZE)
    for y in range(9,SIZE-9):
        surroundings=np.median(np.stack([gray[y-8],gray[y-6],gray[y+6],gray[y+8]]),axis=0)
        support[y]=np.mean((surroundings-gray[y]>22)[int(SIZE*.08):int(SIZE*.92)])
    bands=[(.17,.32),(.34,.52),(.70,.87)]
    scores=[float(support[int(a*SIZE):int(b*SIZE)].max()) for a,b in bands]
    if sum(v>=.34 for v in scores)<2:
        return {'valid':False,'error':'לא זוהו קווי העזר של תא מהתבנית. יש להעלות צילום של התא עם האות וקווי העזר, ולא תמונה רגילה.','guideScores':scores}
    return {'valid':True,'guideScores':scores}

def source_issues(glyphs):
    issues=[]
    for g in glyphs:
        original=g.get('sourceOriginal') or g.get('original')
        if not original:
            issues.append({'char':g.get('char',''),'error':'חסר צילום התא המקורי. העלו צילום חדש מהתבנית.'})
            continue
        check=validate_source_cell(decode(original))
        if not check['valid']:issues.append({'char':g['char'],'error':check['error']})
    return issues


def digitize_approved(data):
    glyphs=data['glyphs'];validate_approvals(glyphs)
    result=[]
    for g in glyphs:
        if g.get('mask'):
            mask=mask_from_url(g['mask']);warnings=[w for w in g.get('warnings',[]) if w!='בדקו שהחילוץ שומר על הציור המקורי']
        else:
            mask,warnings=extract_cell(decode(g['original']),int(data.get('threshold',145)))
        # An empty cell is no reason to refuse the font. The child draws the letter on
        # the blank canvas in the editor, which is only reachable past this step, so
        # refusing here left them with no way forward at all.
        empty=not mask.any()
        if empty:warnings=[*warnings,EMPTY_HINT]
        result.append({**g,'mask':png(255-mask),'initial':png(255-mask),'contours':contours(mask),'warnings':warnings,'empty':empty})
    return {'glyphs':result}

def mask_from_url(url):
    a=cv2.imdecode(np.frombuffer(base64.b64decode(url.split(',')[-1]),np.uint8),cv2.IMREAD_GRAYSCALE)
    return np.uint8(a<128)*255

# cp1252 Latin 1, cp1255 Hebrew, and the Macintosh character set: the bits every
# shipping Hebrew font declares. Windows and Word read these to decide which scripts
# a font may be used for, and a font declaring none is offered in the menu but never
# applied to Hebrew text.
CODEPAGES=(1<<0)|(1<<5)|(1<<29)

def hebrew_gsub():
    """An empty GSUB whose script list names Hebrew, so shapers see a Hebrew font."""
    t=newTable('GSUB');t.table=otTables.GSUB();t.table.Version=0x00010000
    scripts=otTables.ScriptList();scripts.ScriptRecord=[]
    for tag in ('DFLT','hebr'):
        record=otTables.ScriptRecord();record.ScriptTag=tag
        script=otTables.Script();default=otTables.DefaultLangSys()
        default.LookupOrder=None;default.ReqFeatureIndex=0xFFFF
        default.FeatureIndex=[];default.FeatureCount=0
        script.DefaultLangSys=default;script.LangSysRecord=[];script.LangSysCount=0
        record.Script=script;scripts.ScriptRecord.append(record)
    scripts.ScriptCount=len(scripts.ScriptRecord);t.table.ScriptList=scripts
    t.table.FeatureList=otTables.FeatureList();t.table.FeatureList.FeatureRecord=[];t.table.FeatureList.FeatureCount=0
    t.table.LookupList=otTables.LookupList();t.table.LookupList.Lookup=[];t.table.LookupList.LookupCount=0
    return t

def base_gdef(glyphnames):
    """Every letter is a base glyph; without GDEF some engines guess."""
    t=newTable('GDEF');t.table=otTables.GDEF();t.table.Version=0x00010000
    classes=otTables.GlyphClassDef();classes.classDefs={g:1 for g in glyphnames}
    t.table.GlyphClassDef=classes
    t.table.AttachList=None;t.table.LigCaretList=None;t.table.MarkAttachClassDef=None
    return t

def win_gasp():
    """Windows' GDI reads 'gasp' to decide whether to grid-fit and anti-alias.
    With no gasp table it grid-fits unhinted outlines without grayscale, which
    makes handwriting look jagged and broken up on a PC."""
    t=newTable('gasp');t.version=1;t.gaspRange={0xFFFF:0x000F}
    return t

# The letters with neither an ascender nor a descender: the ones that define
# where the body of the writing sits.
BODY='אבגדהחטמסערשת'

def ink_baseline(masks):
    """The row the writing rests on, measured in cell rows.

    The worksheet's printed line is a help, not a rule — children were never
    required to write on it — so fixing the baseline at a set fraction of the
    cell can leave a whole font sitting most of an em below the line it is
    typed on, which no font size corrects. So take where each body letter's ink
    ends and use the median of those: a stray pen mark drags one letter down,
    never the median of thirteen.
    """
    feet=[]
    for m in masks:
        rows=np.where((m>0).any(axis=1))[0]
        if rows.size:feet.append(int(rows.max()))
    return float(np.median(feet)) if feet else None

def make_font(data):
    glyphs=data['glyphs']; validate_approvals(glyphs); expected=set(chr(c) for c in range(0x5d0,0x5eb))
    if len(glyphs)!=27 or {g['char'] for g in glyphs}!=expected:raise ValueError('נדרשות כל 27 האותיות')
    name=data.get('name','My Hebrew Font').strip()[:60] or 'My Hebrew Font'
    fb=FontBuilder(1000,isTTF=True)
    names=['.notdef','space']+['uni%04X'%ord(g['char']) for g in glyphs]
    fb.setupGlyphOrder(names); outlines={}; metrics={}; cmap={32:'space'}
    # .notdef stands in for any character the font has no letter for, such as Latin
    # or punctuation. A hollow box reads as "this character is missing"; a solid one
    # fills the page with black and reads as a broken font.
    pen=TTGlyphPen(None)
    for box,order in (((50,0,350,500),((0,1),(0,3),(2,3),(2,1))),((90,40,310,460),((0,1),(2,1),(2,3),(0,3)))):
        pts=[(box[i],box[j]) for i,j in order]
        pen.moveTo(pts[0])
        for q in pts[1:]:pen.lineTo(q)
        pen.closePath()
    outlines['.notdef']=pen.glyph(); metrics['.notdef']=(400,50)
    outlines['space']=TTGlyphPen(None).glyph();metrics['space']=(260,0)
    masks={g['char']:mask_from_url(g['mask']) for g in glyphs}
    # The facilitator's baseline control stays, but it is now a nudge away from
    # where the writing really sits instead of a fraction of the cell. Left at
    # its default it does nothing, so an untouched slider gets the measurement.
    measured=ink_baseline([masks[c] for c in BODY if c in masks])
    baseline=(measured if measured is not None else .43*SIZE)+(float(data.get('baseline',.43))-.43)*SIZE
    scale=500/(SIZE*.19)
    ymin=0;ymax=750
    for g,gn in zip(glyphs,names[2:]):
        mask=masks[g['char']]; cs=contours(mask); xx=np.where(mask>0)[1];left=int(xx.min()) if len(xx) else 0
        pen=TTGlyphPen(None)
        for c in cs:
            pts=[(round((x-left)*scale+55),round((baseline-y)*scale)) for x,y in c['points']]
            area=sum(pts[i][0]*pts[(i+1)%len(pts)][1]-pts[(i+1)%len(pts)][0]*pts[i][1] for i in range(len(pts)))
            if (area>0) != c['hole']:pts.reverse()
            pen.moveTo(pts[0])
            for p in pts[1:]:pen.lineTo(p)
            pen.closePath()
            ymin=min(ymin,min(p[1] for p in pts));ymax=max(ymax,max(p[1] for p in pts))
        outlines[gn]=pen.glyph();metrics[gn]=(max(140,round((int(xx.max())-left)*scale+110)) if len(xx) else 400,55 if len(xx) else 0)
        cmap[ord(g['char'])]=gn
    fb.setupCharacterMap(cmap);fb.setupGlyf(outlines);fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ymax+80,descent=ymin-80)
    identity=json.dumps({'name':name,'baseline':baseline,'glyphs':[(g['char'],g['mask']) for g in sorted(glyphs,key=lambda g:g['char'])]},ensure_ascii=False,sort_keys=True).encode()
    fingerprint=hashlib.sha256(identity).hexdigest()[:12]
    # A Hebrew name leaves only the dashes behind, and a PostScript name that
    # starts with '-' is malformed. Fall back unless a real letter survives.
    slug=re.sub(r'-{2,}','-',re.sub(r'[^A-Za-z0-9-]','',name.replace(' ','-'))).strip('-')[:30]
    if not re.search(r'[A-Za-z0-9]',slug):slug='HebrewFont'
    ps_name=f'{slug}-v2-{fingerprint}-Regular'
    display_family=name+' '+fingerprint[:6].upper()
    fb.setupNameTable({'familyName':display_family,'styleName':'Regular','typographicFamily':display_family,'typographicSubfamily':'Regular','uniqueFontIdentifier':ps_name+';2.0','fullName':display_family+' Regular','psName':ps_name,'version':'Version 2.0'})
    fb.setupOS2(sTypoAscender=ymax+80,sTypoDescender=ymin-80,usWinAscent=ymax+80,usWinDescent=abs(ymin-80),sTypoLineGap=0,fsSelection=0x40,ulCodePageRange1=CODEPAGES,achVendID='HFL ')
    fb.font['OS/2'].panose.bWeight=5
    # fontTools defaults fsType to 4, "preview and print": a document written in
    # the font opens read-only for anyone who does not have it installed. A child's
    # own handwriting should travel with no such restriction.
    fb.font['OS/2'].fsType=0
    fb.font['GSUB']=hebrew_gsub();fb.font['GDEF']=base_gdef(names[1:])
    fb.font['gasp']=win_gasp()
    fb.setupPost();fb.setupMaxp()
    out=io.BytesIO();fb.save(out);return out.getvalue()
