import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from huggingface_hub import hf_hub_download

device = "cuda" if torch.cuda.is_available() else "cpu"
enc = tiktoken.get_encoding("gpt2")
vocab_size2 = enc.n_vocab
block_size2 = 128
embed_dim2 = 384
num_heads2 = 6
num_layers2 = 6
dropout2 = 0.1

class BigMultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(embed_dim2, embed_dim2, bias=False)
        self.query = nn.Linear(embed_dim2, embed_dim2, bias=False)
        self.value = nn.Linear(embed_dim2, embed_dim2, bias=False)
        self.proj = nn.Linear(embed_dim2, embed_dim2)
        self.drop = nn.Dropout(dropout2)
        self.register_buffer("mask", torch.tril(torch.ones(block_size2, block_size2)))
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x).view(B, T, num_heads2, C // num_heads2).transpose(1, 2)
        q = self.query(x).view(B, T, num_heads2, C // num_heads2).transpose(1, 2)
        v = self.value(x).view(B, T, num_heads2, C // num_heads2).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (C // num_heads2) ** -0.5
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        out = att @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)

class BigTransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = BigMultiHeadAttention()
        self.mlp = nn.Sequential(nn.Linear(embed_dim2, 4 * embed_dim2), nn.GELU(), nn.Linear(4 * embed_dim2, embed_dim2), nn.Dropout(dropout2))
        self.ln1 = nn.LayerNorm(embed_dim2)
        self.ln2 = nn.LayerNorm(embed_dim2)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class BigMiniLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size2, embed_dim2)
        self.pos_emb = nn.Embedding(block_size2, embed_dim2)
        self.drop = nn.Dropout(dropout2)
        self.blocks = nn.Sequential(*[BigTransformerBlock() for _ in range(num_layers2)])
        self.ln_f = nn.LayerNorm(embed_dim2)
        self.head = nn.Linear(embed_dim2, vocab_size2, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size2), targets.view(-1)) if targets is not None else None
        return logits, loss

CKPT_PATH = hf_hub_download(repo_id="abdullah-vega/vega-1-arc", filename="mini_gpt_v3_chat.pt")
model = BigMiniLLM().to(device)
_ck = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(_ck["model_state"] if "model_state" in _ck else _ck)
model.eval()

API_KEY = os.environ.get("VEGA_API_KEY", "")

def respond(message, history):
    model.eval()
    parts = []
    if history:
        for h in history[-3:]:
            if isinstance(h, dict):
                if h.get("role") == "user":
                    parts.append("User: " + str(h.get("content", "")))
                elif h.get("role") == "assistant":
                    parts.append("Assistant: " + str(h.get("content", "")))
    parts.append("User: " + message)
    parts.append("Assistant:")
    text = chr(10).join(parts)
    ids = enc.encode(text)
    if len(ids) > 90:
        ids = ids[-90:]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = []
    with torch.no_grad():
        for _ in range(80):
            logits, _ = model(idx[:, -128:])
            probs = torch.softmax(logits[0, -1] / 0.7, dim=-1)
            nxt = torch.multinomial(probs, 1)
            if nxt.item() == enc.eot_token:
                break
            out.append(nxt.item())
            idx = torch.cat([idx, nxt.unsqueeze(0)], dim=1)
            if idx.size(1) > 200:
                break
    ans = enc.decode(out).strip()
    if "User:" in ans:
        ans = ans.split("User:")[0].strip()
    return ans

app = FastAPI(title="vega-1-arc API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ChatRequest(BaseModel):
    message: str
    history: list = []

@app.get("/health")
def health():
    return {"status": "ok", "model": "vega-1-arc"}

@app.post("/chat")
def chat(req: ChatRequest, x_api_key: str = Header(default="")):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return {"reply": respond(req.message, req.history)}
