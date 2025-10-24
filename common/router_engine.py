from sentence_transformers import SentenceTransformer, util
import torch

ROUTER_EXAMPLES = [
    # L1 — basic generic help
    {"level": "L1", "text": "How do I check my data balance?"},
    {"level": "L1", "text": "How to recharge my phone?"},
    {"level": "L1", "text": "Why was money deducted from my balance?"},  
    {"level": "L1", "text": "Why am I charged extra on my plan?"},       

    # L2 — account-specific or refund-related
    {"level": "L2", "text": "I want a refund for a failed recharge."},
    {"level": "L2", "text": "Please check my last transaction deduction."},  
    {"level": "L2", "text": "Resolve my billing issue for account 98765."},  
    {"level": "L2", "text": "My balance was deducted incorrectly."},          

    # L3 — system-level, MCP or database queries
    {"level": "L3", "text": "Adjust billing for user 12345."},
    {"level": "L3", "text": "Fetch account info for customer Ravi."},
    {"level": "L3", "text": "Run MCP to get customer account details."},     
]


class Router:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.examples = ROUTER_EXAMPLES
        self.embeddings = self.model.encode([e["text"] for e in self.examples], convert_to_tensor=True)

    def classify(self, query: str):
        query_emb = self.model.encode(query, convert_to_tensor=True)
        sims = util.cos_sim(query_emb, self.embeddings)[0]
        best_idx = int(torch.argmax(sims))
        best = self.examples[best_idx]
        confidence = float(sims[best_idx])
        
        next_level = None
        if confidence < 0.5 and best["level"] == "L1":
            next_level = "L2"
        elif confidence < 0.7 and best["level"] == "L2":  # raised threshold
            next_level = "L3"
        
        requires_mcp = best["level"] == "L3"
        return {
            "level": best["level"],
            "score": confidence,
            "requires_mcp": requires_mcp,
            "escalate_to": next_level,
        }

