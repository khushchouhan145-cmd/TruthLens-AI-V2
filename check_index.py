import pickle
from pathlib import Path

# Check the saved index file
index_path = Path('rag_engine/index/sklearn_index.pkl')
model_path = Path('rag_engine/index/embedding_model.pkl')

print('=== INDEX FILE ===')
print(f'Path: {index_path}')
print(f'Exists: {index_path.exists()}')

if index_path.exists():
    with open(index_path, 'rb') as f:
        data = pickle.load(f)
    embeddings = data.get('embeddings')
    if embeddings is not None:
        dim = embeddings.shape[1] if len(embeddings) > 0 else 'N/A'
        print(f'Vector count: {len(embeddings)}')
        print(f'Dimension: {dim}')

print()
print('=== EMBEDDING MODEL FILE ===')
print(f'Path: {model_path}')
print(f'Exists: {model_path.exists()}')

if model_path.exists():
    with open(model_path, 'rb') as f:
        pipeline = pickle.load(f)
    svd = pipeline.named_steps['truncatedsvd']
    print(f'Fitted: {hasattr(svd, "components_")}')
    print(f'Dimension: {svd.components_.shape[0]}')
    print(f'n_components param: {svd.n_components}')