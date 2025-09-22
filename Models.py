from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.linalg import svds
import seaborn as sns
import matplotlib.pyplot as plt
from lenskit.data import Dataset, ItemListCollection
from lenskit.splitting import split_temporal_fraction
from lenskit.pipeline import topn_pipeline
from lenskit.basic import PopScorer, BiasScorer
from lenskit.als import ImplicitMFScorer, BiasedMFScorer
from lenskit.sklearn.svd import BiasedSVDScorer
from lenskit import batch
from lenskit import score, predict, recommend
from lenskit.splitting import split_global_time
from lenskit.metrics import RunAnalysis, RMSE, RBP, NDCG, RecipRank, Hit
from lenskit.metrics.ranking import MeanPopRank
from hybook import BookTagMFScorer


def recommend_using_hybrid(train_data, test_data, components, loss = "bpr", embedding_size = 50):
    print("Loading dataset using Dataset.load()...")
    ds = Dataset.load(train_data)

    # Print schema information
    print("\nDataset Schema:")
    print(ds.schema.model_dump_json(indent=2))

    # Get interaction data with ratings
    interactions = ds.relationships('shelve').pandas()
    print("\nSample interactions with ratings:")
    print(interactions.head())

    # Load the test data
    print("\nLoading test data...")
    td = pd.read_parquet(test_data)
    test_dataset = ItemListCollection.from_df(td, ['user_id'])

    # Create and train the model
    print("\nTraining model...")
    btmf_model = BookTagMFScorer(
        embedding_size=embedding_size,
        components=components,  # Use all components (authors, genres, subjects)
        loss=loss, # Number of negative samples per positive
    )

    # Create pipeline
    btmf_pipe = topn_pipeline(btmf_model)

    # Train the model
    print("Training pipeline...")
    btmf_pipe.train(ds)

    # Generate recommendations
    print("\nGenerating recommendations...")
    btmf_recs = batch.recommend(btmf_pipe, test_dataset)

    ra = RunAnalysis()
    ra.add_metric(NDCG(k=50))
    tmf_results = ra.compute(btmf_recs, test_dataset)

    return tmf_results.list_summary()


def recommend_using_pop(train_data, test_data):
    print("Loading dataset using Dataset.load()...")
    ds = Dataset.load(train_data)

    pop_model = PopScorer()
    pop_pipe = topn_pipeline(pop_model)
    pop_pipe.train(ds)

    # Load the test data
    print("\nLoading test data...")
    td = pd.read_parquet(test_data)
    test_dataset = ItemListCollection.from_df(td, ['user_id'])

    pop_recs = batch.recommend(pop_pipe, test_dataset)

    ra = RunAnalysis()
    ra.add_metric(NDCG(k=50))
    pop_results = ra.compute(pop_recs, test_dataset)

    return pop_results.list_summary()


def recommend_using_IMF(train_data, test_data, N = 50):
    print("Loading dataset using Dataset.load()...")
    ds = Dataset.load(train_data)

    imf_model = ImplicitMFScorer(features=50)
    imf_pipe = topn_pipeline(imf_model)
    imf_pipe.train(ds)

    # Load the test data
    print("\nLoading test data...")
    td = pd.read_parquet(test_data)
    test_dataset = ItemListCollection.from_df(td, ['user_id'])

    imf_recs = batch.recommend(imf_pipe, test_dataset, n=N)

    ra = RunAnalysis()
    ra.add_metric(NDCG(k=N))
    imf_results = ra.compute(imf_recs, test_dataset)
    # print(imf_results.list_summary())
    return imf_results.list_summary()