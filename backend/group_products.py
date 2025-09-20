import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util
from PIL import Image
import json
from torchvision import transforms, models
import os

# Load models
text_model = SentenceTransformer('all-MiniLM-L6-v2')
image_model = models.resnet50(weights='IMAGENET1K_V1')
image_model.fc = torch.nn.Identity()  # remove classification head
image_model.eval()

# Preprocessing for images
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def get_image_embedding(image_url):
    """
    Returns a 2048-dim embedding for the image.
    If image_url is not a local path, returns a dummy zero vector.
    """
    try:
        if image_url.startswith('http'):
            # For URLs, skip actual processing in this demo
            return np.zeros(2048)
        else:
            img = Image.open(image_url).convert("RGB")
    except FileNotFoundError:
        print(f"Warning: Image file not found at {image_url}. Using dummy embedding.")
        return np.zeros(2048)

    with torch.no_grad():
        tensor = preprocess(img).unsqueeze(0)
        embedding = image_model(tensor)
    return embedding.squeeze().numpy()

def group_products(products):
    """
    Groups products based on text + image similarity.
    If images are nearly identical, they will NOT be grouped.
    """
    text_embeddings = text_model.encode(
        [p["name"] + " " + p.get("description", "") for p in products]
    )
    image_embeddings = [get_image_embedding(p["image"]) for p in products]

    groups = []
    visited = set()

    for i in range(len(products)):
        if i in visited:
            continue
        group_members = [products[i]]
        visited.add(i)
        for j in range(i + 1, len(products)):
            if j in visited:
                continue

            # Compute text similarity
            text_sim = util.cos_sim(text_embeddings[i], text_embeddings[j]).item()

            # Compute image similarity
            img_sim = 0.0
            norm_i = np.linalg.norm(image_embeddings[i])
            norm_j = np.linalg.norm(image_embeddings[j])
            if norm_i > 0 and norm_j > 0:
                img_sim = np.dot(image_embeddings[i], image_embeddings[j]) / (norm_i * norm_j)

            # ❌ If images are almost identical, skip grouping
            if img_sim > 0.98:
                continue

            # Combined similarity
            combined_score = 0.6 * text_sim + 0.4 * img_sim
            if combined_score > 0.75:
                group_members.append(products[j])
                visited.add(j)

        groups.append(group_members)
    return groups

if __name__ == "__main__":
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    products_json_path = os.path.join(backend_dir, "products.json")

    with open(products_json_path, "r") as f:
        products_data = json.load(f)

    # Step 1: Group products
    grouped_products_raw = group_products(products_data)

    # Step 2: Merge sellers for grouped products
    final_grouped_products = []
    for group in grouped_products_raw:
        if not group:
            continue

        # Take the first product as representative
        representative_product = group[0].copy()
        all_sellers = []
        seen_seller_ids = set()

        for product_in_group in group:
            for seller in product_in_group["sellers"]:
                if seller["sellerId"] not in seen_seller_ids:
                    all_sellers.append(seller)
                    seen_seller_ids.add(seller["sellerId"])
        
        representative_product["sellers"] = all_sellers
        final_grouped_products.append(representative_product)

    print(f"Found {len(final_grouped_products)} product groups.")

    # Step 3: Save grouped products to JSON
    grouped_products_output_path = os.path.join(backend_dir, "grouped_products.json")
    with open(grouped_products_output_path, "w") as f:
        json.dump(final_grouped_products, f, indent=2)

    print(f"Grouped products saved to {grouped_products_output_path}")
