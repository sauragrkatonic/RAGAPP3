#!/usr/bin/env python
# coding: utf-8

# In[1]:


#pip install google-generativeai google-cloud-aiplatform "pinecone-client[grpc]" pymupdf pillow reportlab


# In[2]:


import os, io, fitz, uuid, json
from PIL import Image
from pathlib import Path
import tempfile
import shutil


# In[3]:
from PIL import Image

# Create a temporary directory that is guaranteed to be writable.
# This resolves the PermissionError without needing to change system permissions.
# The directory will be automatically removed by the OS after a system restart.
try:
    IMG_OUT = Path(tempfile.mkdtemp())
except Exception as e:
    print(f"Failed to create a temporary directory: {e}")
    # Fallback to the original path if tempfile fails, though this may still cause a PermissionError.
    IMG_OUT = Path("data/images")
    IMG_OUT.mkdir(parents=True, exist_ok=True)


# In[4]:


import numpy as np


# In[5]:


def extract_pdf(pdf_path: str):
    doc = fitz.open(pdf_path)
    for pno in range(len(doc)):
        page = doc[pno]
        # page text
        text = page.get_text("text").strip()
        yield {"page": pno+1, "modality":"text", "text": text}

        # page images
        for img_xref, *_ in page.get_images(full=True):
            img_dict = doc.extract_image(img_xref)  # binary + ext
            ext = img_dict["ext"]; data = img_dict["image"]
            img_id = f"{Path(pdf_path).stem}_p{pno+1}_{img_xref}.{ext}"
            out_path = IMG_OUT / img_id
            with open(out_path, "wb") as f: f.write(data)
            yield {"page": pno+1, "modality":"image", "image_path": str(out_path)}


# In[6]:


from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch


# In[7]:


# BLIP for captions
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")


# In[8]:


# CLIP for embeddings
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


# In[9]:


def caption_image(image_path: str):
    image = Image.open(image_path).convert("RGB")
    inputs = blip_processor(images=image, return_tensors="pt")
    out = blip_model.generate(**inputs)
    caption = blip_processor.decode(out[0], skip_special_tokens=True)
    return caption


# In[11]:


def embed_text_chunked(text, max_len=77, overlap=10):
    tokens = clip_processor.tokenizer(text, truncation=False)["input_ids"]
    embeddings = []
    for i in range(0, len(tokens), max_len - overlap):
        segment = tokens[i:i + max_len]
        chunk_text = clip_processor.tokenizer.decode(segment)
        inputs = clip_processor(text=[chunk_text], return_tensors="pt", truncation=True, padding="max_length", max_length=max_len)
        outputs = clip_model.get_text_features(**inputs)
        vec = outputs.detach().cpu().numpy()[0]
        embeddings.append(vec / np.linalg.norm(vec))
    return np.mean(embeddings, axis=0)


# In[12]:


def embed_image_mm(image_path: str):
    caption = caption_image(image_path)
    return embed_text_chunked(caption)


# In[13]:


#pip install pinecone


# In[14]:


from pinecone import Pinecone
from pinecone import ServerlessSpec


# In[15]:


pc = Pinecone(api_key="pcsk_6yq5yy_JCcg7mc9kvuje4EkKgSmqeoEJuGiuoZK8VmHKKw3pz6WDshyf31YuSgJJ7VA8Mr")


# In[16]:


# pc.create_index(
#     name="example-index",
#     dimension=768,
#     metric="cosine",
#     spec=ServerlessSpec(cloud="aws", region="us-east-1")
# )


# In[17]:


print(pc.list_indexes())


# In[18]:


index_name = "mm-rag"
if index_name not in [x.name for x in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=512,  # must match embedding size
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
index = pc.Index(index_name)


# In[19]:


index = pc.Index(index_name)
index


# In[20]:


index


# In[21]:


def ingest_pdf(pdf_path: str, doc_id: str):
    vectors = []
    for item in extract_pdf(pdf_path):
        if item["modality"] == "text" and item["text"]:
            v = embed_text_chunked(item["text"])
            vectors.append((
                f"{doc_id}-p{item['page']}-t-{uuid.uuid4().hex}",
                v,
                {"doc_id": doc_id, "page": item["page"], "modality": "text", "text": item["text"]}
            ))
        elif item["modality"] == "image":
            v = embed_image_mm(item["image_path"])
            vectors.append((
                f"{doc_id}-p{item['page']}-i-{uuid.uuid4().hex}",
                v,
                {"doc_id": doc_id, "page": item["page"], "modality": "image", "image_path": item["image_path"]}
            ))

        # batch upsert every ~100 items to keep memory low
        if len(vectors) >= 100:
            index.upsert(vectors=vectors)
            vectors = []
    if vectors:
        index.upsert(vectors=vectors)


# In[22]:


def search(query, top_k=8, filters=None):
    qv = embed_text_chunked(query)
    qv_list = qv.tolist()
    res = index.query(
        vector=qv_list,
        top_k=top_k,
        include_metadata=True,
        filter=filters or {}
    )
    return res.matches


# In[23]:


#pip install --upgrade google-generativeai


# In[24]:


#pip show google-generativeai


# In[25]:


import google.generativeai as genai

# The genai.configure method is the correct way to set up the API key globally.
genai.configure(api_key="AIzaSyB1t3iLirAj6BpPn233GGCXMP36e6kgX0Y")
# This is the correct object to use for generating content.
llm = genai.GenerativeModel("gemini-1.5-flash")


# In[26]:


#llm


# In[27]:


from google.genai import types


# In[29]:


from google import genai
from google.genai import types

# The client variable here is a duplicate and not needed if you use the `llm` object.
# client = genai.Client(api_key="AIzaSyB1t3iLirAj6BpPn233GGCXMP36e6kgX0Y")

def build_and_ask(matches, user_question: str) -> str:
    parts = []

    # Add text context parts
    for m in matches:
        md = m.metadata
        if md.get("modality") == "text" and md.get("text"):
            snippet = md["text"][:1200]
            text_prompt = f"(doc={md['doc_id']} page={md['page']} score={m.score:.3f}) {snippet}"
            parts.append(types.Part(text=text_prompt))

    # Add image parts correctly using from_bytes
    images = [m for m in matches if m.metadata.get("modality") == "image"]
    for m in images:
        img_bytes = open(m.metadata["image_path"], "rb").read()
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

    # Add the final user question as text
    parts.append(types.Part(text=user_question))

    # This is the corrected line. Use the `llm` object directly.
    response = llm.generate_content(contents=parts)
    return response.text, images

def build_and_ask2(matches, user_question: str) -> str:
    parts = []

    # Add text context parts
    for m in matches:
        md = m.metadata
        if md.get("modality") == "text" and md.get("text"):
            snippet = md["text"][:1200]
            text_prompt = f"(doc={md['doc_id']} page={md['page']} score={m.score:.3f}) {snippet}"
            parts.append(types.Part(text=text_prompt))

    # Add image parts
    images = [m for m in matches if m.metadata.get("modality") == "image"]
    for m in images:
        img_bytes = open(m.metadata["image_path"], "rb").read()
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

    # Add the final user question as text
    parts.append(types.Part(text=user_question))

    # Corrected line: Wrap the parts in a Content object and put it in a list
    response = llm.generate_content(contents=parts)
    
    return response.text, images

def build_and_ask3(matches, user_question: str) -> str:
    contents = []

    # Add text context parts
    for m in matches:
        md = m.metadata
        if md.get("modality") == "text" and md.get("text"):
            snippet = md["text"][:1200]
            text_prompt = f"(doc={md['doc_id']} page={md['page']} score={m.score:.3f}) {snippet}"
            contents.append(text_prompt)

    # Add image parts directly
    images = [m for m in matches if m.metadata.get("modality") == "image"]
    for m in images:
        with open(m.metadata["image_path"], "rb") as f:
            img_bytes = f.read()
            img = Image.open(io.BytesIO(img_bytes))
            #img_bytes = open(m.metadata["image_path"], "rb").read()
            contents.append(img)

    # Add the final user question as text
    contents.append(user_question)

    # Pass the list of mixed content directly to generate_content
    response = llm.generate_content(contents=contents)
    
    return response.text, images

def build_and_ask4(matches, user_question):
    contents = []
    unique_images = {}

    # Add text context parts
    for m in matches:
        md = m.metadata
        if md.get("modality") == "text" and md.get("text"):
            snippet = md["text"][:1000]
            contents.append(f"(doc={md['doc_id']} page={md['page']}, score={m.score:.3f}) {snippet}")

    # Add image parts and deduplicate
    images = [m for m in matches if m.metadata.get("modality") == "image"][:3]
    for m in images:
        image_path = m.metadata["image_path"]
        if image_path not in unique_images:
            unique_images[image_path] = m
            with open(image_path, "rb") as f:
                img_bytes = f.read()
                img = Image.open(io.BytesIO(img_bytes))
                contents.append(img)
    
    # Add the final user question as text
    contents.append(user_question)

    # Pass the list of mixed content directly to generate_content
    response = llm.generate_content(contents=contents)

    return response.text, list(unique_images.values())
# In[31]:


from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from textwrap import wrap


# In[32]:


def save_answer_pdf(answer_text: str, matches, out_path="answer.pdf"):
    c = canvas.Canvas(out_path, pagesize=A4)
    W, H = A4
    margin = 50
    y = H - margin
    # Title
    c.setFont("Helvetica-Bold", 14); c.drawString(margin, y, "RAG Answer"); y -= 24
    # Text
    c.setFont("Helvetica", 11)
    for line in wrap(answer_text, 105):
        if y < 120: c.showPage(); y = H - margin; c.setFont("Helvetica", 11)
        c.drawString(margin, y, line); y -= 14

    # Images (top-3)
    shown = 0
    for m in matches:
        md = m.metadata
        if md.get("modality") == "image" and os.path.exists(md["image_path"]):
            if y < 260: c.showPage(); y = H - margin
            c.setFont("Helvetica-Oblique", 10)
            c.drawString(margin, y, f"Image (doc={md['doc_id']}, page={md['page']}, score={m.score:.3f})"); y -= 10
            img = ImageReader(md["image_path"])
            c.drawImage(img, margin, y-220, width=W-2*margin, height=220, preserveAspectRatio=True, anchor='n')
            y -= 230
            shown += 1
            if shown >= 3: break
    c.save()
    return out_path


# In[46]:


# pdf_path = "C:/Users/Lenovo/Downloads/22365_13_Solving Domain-Specific problems using LLMs_v7.pdf"


# In[47]:


# doc_id = "Domain specific problems"
# ingest_pdf(pdf_path, doc_id)


# In[129]:


# q = "EXPLAIN ME FIIGURE 4"
# matches = search(q, top_k=12, filters={"doc_id": {"$eq": doc_id}})
#answer = answer_query(q, matches)
#pdf_path = save_answer_pdf(answer, matches, out_path="rag_answer.pdf")
#print("Saved:", pdf_path)


# In[130]:


#matches


# In[131]:


# def build_and_ask2(matches, user_question, llm):
#     parts = []
#
#     # Step 1: Add text chunks as Parts
#     for m in matches:
#         md = m.metadata
#         if md.get("modality") == "text" and md.get("text"):
#             snippet = md["text"][:1000]
#             parts.append(types.Part(text=f"(doc={md['doc_id']} page={md['page']}, score={m.score:.3f}) {snippet}"))
#
#     # Step 2: Add images as Parts
#     # images = [m for m in matches if m.metadata.get("modality") == "image"][:3]
#     # for m in images:
#     #     with open(m.metadata["image_path"], "rb") as f:
#     #         img_bytes = f.read()
#     #     parts.append(
#     #         types.Part(
#     #             inline_data=types.Blob(mime_type="image/png", data=img_bytes)
#     #         )
#     #     )
#
#     # Step 3: Add user’s question as Part
#     parts.append(types.Part(text=user_question))
#
#     # Step 4: Query Gemini
#     response = llm.generate_content([types.Content(role="user", parts=parts)])
#
#     return response.text #, [m.metadata["image_path"] for m in images]


# In[132]:


# answer = build_and_ask2(matches, q, llm)
#
# print("Answer:\n", answer)
#for img in imgs:
    #display(Image.open(img))


# In[133]:


# text, images = build_and_ask(matches, q)


# In[134]:


# path = images[0]["metadata"]["image_path"]
#


# In[135]:


#from IPython.display import Image, display
#display(Image(filename=r"data\images\22365_13_Solving Domain-Specific problems using LLMs_v7_p33_139.png"))


# In[137]:


import streamlit as st
from PIL import Image

def answer_with_images(text, images):
    # Display the answer text
    st.subheader("💡 Answer")
    st.write(text)

    # Display relevant images
    st.subheader("📷 Relevant Images")
    for image in images:
        if image["score"] > 0.75:
            img = Image.open(image["metadata"]["image_path"])
            st.image(
                img,
                caption=f"Doc: {image['metadata'].get('doc_id','?')} | "
                        f"Page: {image['metadata'].get('page','?')} | "
                        f"Score: {image['score']:.2f}",
                use_column_width=True
            )

def answer_with_images2(text, images):
    # Display the answer text
    st.subheader("💡 Answer")
    #st.write(text)

    # Display relevant images
    st.subheader("📷 Relevant Images")
    for image in images:
        if image.score > 0.80:  # <-- use .score instead of ["score"]
            img = Image.open(image.metadata["image_path"])
            st.image(
                img,
                caption=f"Doc: {image.metadata.get('doc_id','?')} | "
                        f"Page: {image.metadata.get('page','?')} | "
                        f"Score: {image.score:.2f}",
                use_container_width=True
            )