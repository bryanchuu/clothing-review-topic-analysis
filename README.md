# Topic Analysis of Clothing Reviews with Embeddings

Analysis of women's clothing e-commerce reviews using OpenAI text embeddings: visualising review clusters, categorising feedback by topic, and finding similar reviews with a vector database.

## About

This project is adapted from DataCamp's **Topic Analysis of Clothing Reviews with Embeddings** project (Associate AI Engineer for Developers track), rebuilt to run locally in a Jupyter notebook.

### What the notebook does

- **Embeddings:** embeds ~22,600 reviews with `text-embedding-3-small`, in batches to stay within the API's per-request token limit
- **Visualisation:** reduces the embeddings to 2D with PCA + t-SNE and plots them coloured by star rating
- **Feedback categorization:** finds the reviews closest to the topics quality, fit, style and comfort, comparing single-word queries with descriptive phrases
- **Similarity search:** stores the reviews in a ChromaDB vector database and returns the 3 reviews most similar to any given text

### Changes from the original

- **Caching:** embeddings are saved to `embeddings.npy` and the ChromaDB collection persists in `chroma_db/`, so reruns don't call the API again
- **Batched requests:** reviews are embedded in batches of 500 (the original embedded everything in one request)
- **Improved categorization:** descriptive category phrases retrieve more informative reviews, including complaints
- **More robust similarity search:** the self-match is filtered out by text rather than by position, so the function also works for new reviews

## Key findings

- Low-rated reviews cluster together in the t-SNE plot, so the embeddings capture sentiment from the text alone
- Descriptive queries return far richer matches than single words
- Many reviews cover several topics at once

## Setup

1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # macOS/Linux
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the project root with your OpenAI API key:
   ```
   OPENAI_API_KEY=your-key-here
   ```

## Usage

Open `clothing_review_analysis.ipynb` in VS Code or Jupyter, select the `venv` kernel, and run all cells.

The first run calls the API to generate the embeddings (roughly 1.75M tokens, a few cents with `text-embedding-3-small`). Later runs load the cached embeddings and the stored ChromaDB collection instead.

## Data

[Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) by **nicapotato** on Kaggle, licensed under the **Apache License 2.0**. The dataset is included as `clothing_dataset.csv` (renamed from the original file).

## Files

- `clothing_review_analysis.ipynb`: the analysis notebook
- `clothing_dataset.csv`: the review dataset
- `test_api.py`: quick check that your API key and environment work
- `requirements.txt`: pinned dependencies