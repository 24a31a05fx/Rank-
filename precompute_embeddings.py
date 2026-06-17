#!/usr/bin/env python3
"""
Precompute Candidate Embeddings (Offline Step)
==============================================
This script is run as a one-time, offline preprocessing step.
It loads candidates from a JSONL or JSON file, compiles their full profiles
into dense text blocks, embeds them using 'all-MiniLM-L6-v2', and saves
the output embeddings and mapping to an offline cache file.

This ensures 'rank.py' can run completely offline, on CPU, in seconds, 
comfortably meeting the < 5 minute wall-clock constraint.
"""

import os
import sys
import json
import argparse
import time

def parse_args():
    parser = argparse.ArgumentParser(description="Precompute candidate embeddings offline.")
    parser.add_argument(
        "--candidates", 
        type=str, 
        required=True, 
        help="Path to the JSONL or JSON file containing candidates"
    )
    parser.add_argument(
        "--out", 
        type=str, 
        default="./embeddings_cache.json", 
        help="Path to save the precomputed embeddings JSON cache"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default="all-MiniLM-L6-v2", 
        help="HuggingFace sentence-transformer model name"
    )
    return parser.parse_args()

def load_candidates(file_path):
    """Loads candidates from JSON or JSONL format."""
    if not os.path.exists(file_path):
        print(f"Error: Candidate file not found at '{file_path}'", file=sys.stderr)
        sys.exit(1)
        
    print(f"Reading candidates from {file_path}...")
    candidates = []
    
    with open(file_path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)
        
        # Check if file is standard JSON array
        if first_char == "[":
            try:
                candidates = json.load(f)
            except Exception as e:
                print(f"Failed to load as JSON array. Trying line-by-line JSONL. Error: {e}", file=sys.stderr)
                f.seek(0)
                for line_idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        candidates.append(json.loads(line))
                    except Exception as le:
                        print(f"Error parsing line {line_idx+1} as JSONL: {le}", file=sys.stderr)
        else:
            # Load as JSONL
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    candidates.append(json.loads(line))
                except Exception as le:
                    print(f"Error parsing line {line_idx+1} as JSONL: {le}", file=sys.stderr)
                    
    print(f"Successfully loaded {len(candidates)} candidates.")
    return candidates

def build_profile_text(cand):
    """Compiles profile fields, career history, and skills into a dense semantic string."""
    parts = []
    
    # 1. Core Profile Info
    profile = cand.get("profile", {})
    parts.append(f"Headline: {profile.get('headline', '')}")
    parts.append(f"Summary: {profile.get('summary', '')}")
    parts.append(f"Current Title: {profile.get('current_title', '')}")
    parts.append(f"Current Industry: {profile.get('current_industry', '')}")
    
    # 2. Career History Descriptions
    for idx, role in enumerate(cand.get("career_history", [])):
        title = role.get("title", "")
        company = role.get("company", "")
        desc = role.get("description", "")
        parts.append(f"Role {idx+1}: {title} at {company}. Details: {desc}")
        
    # 3. Skills list
    skills_list = [s.get("name", "") for s in cand.get("skills", []) if s.get("name")]
    if skills_list:
        parts.append(f"Skills: {', '.join(skills_list)}")
        
    return " \n ".join(parts)

def main():
    args = parse_args()
    
    # Check dependencies
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("\n[!] 'sentence-transformers' library is not installed.", file=sys.stderr)
        print("Please resolve this first: pip install sentence-transformers torchaudio torch torchvision", file=sys.stderr)
        print("Proceeding is canceled until sentence-transformers is available.\n", file=sys.stderr)
        sys.exit(1)
        
    candidates = load_candidates(args.candidates)
    if not candidates:
        print("No candidates to precompute.", file=sys.stderr)
        sys.exit(1)
        
    print(f"Initializing SentenceTransformer model '{args.model}'...")
    start_time = time.time()
    try:
        model = SentenceTransformer(args.model)
    except Exception as e:
        print(f"Failed to load sentence-transformers model. Error: {e}", file=sys.stderr)
        sys.exit(1)
        
    print(f"Compiling profiles and computing embeddings for {len(candidates)} candidates...")
    
    # We will save the embeddings as a mapping of: {candidate_id: [float_values]}
    cache_data = {}
    
    texts_to_embed = []
    candidate_ids = []
    
    for cand in candidates:
        cid = cand.get("candidate_id")
        if not cid:
            continue
        text = build_profile_text(cand)
        texts_to_embed.append(text)
        candidate_ids.append(cid)
        
    print("Encoding text profiles (this may take a few minutes on CPU for massive sets)...")
    # Batch processing to optimize cpu utilization
    embeddings = model.encode(
        texts_to_embed, 
        batch_size=64, 
        show_progress_bar=True, 
        normalize_embeddings=True
    )
    
    for i, cid in enumerate(candidate_ids):
        # Convert numpy array to standard list for JSON serialization
        cache_data[cid] = embeddings[i].tolist()
        
    # Save cache
    print(f"Writing embeddings cache to '{args.out}'...")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cache_data, f)
        
    end_time = time.time()
    duration = end_time - start_time
    print(f"\n[SUCCESS] Precomputed & saved {len(cache_data)} embeddings in {duration:.2f} seconds.")
    print(f"Cache file size: {os.path.getsize(args.out) / (1024*1024):.2f} MB")
    print(f"Now you can run rank.py completely offline with the cached embeddings!")

if __name__ == "__main__":
    main()
