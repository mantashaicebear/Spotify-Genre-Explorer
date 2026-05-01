# 🎵 Spotify Genre Explorer with PCA

A sophisticated Streamlit application that uses **Principal Component Analysis (PCA)** for music genre exploration and recommendation based on Spotify audio features.

## 📋 Overview

This application implements research-backed PCA methodology for:
- **Audio Fingerprinting**: Converting 11 audio features into robust, low-dimensional representations
- **Genre-Aware Recommendations**: Finding similar songs with genre-match accuracy (target: 89%)
- **Dimensionality Reduction**: Retaining 95% variance while reducing complexity by up to 90%

### Research Papers Referenced

1. **"Music Recommendation Based on Audio Fingerprint"** (arXiv:2310.17655, 2023)
   - PCA retains 95% variance for robust audio fingerprinting
   - Achieves 89% genre-match recommendation accuracy
   - Uses similarity matrix for efficient recommendations

2. **"Fairness in Dimensionality Reduction for Recommendations"**
   - Item-Weighted PCA methodology
   - Fair recommendation systems
   - Preference calibration in reduced spaces

## 🚀 Quick Start

### Installation

1. **Clone/Navigate to the project**:
   ```bash
   cd d:\SPIT_sem_6\ML\ml_experiments\EXP10
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

4. **Open in browser**:
   - The app will automatically open at `http://localhost:8501`
   - Or manually navigate to that URL

## 🎯 Features

### 1. 🎧 Genre Recommendations Tab
- **Song Selection**: Choose any track from the dataset
- **PCA-Based Similarity Search**: Find top-K similar tracks using cosine similarity in PCA space
- **Genre Matching**: Automatic genre accuracy calculation
- **Results Display**: View recommendations with similarity scores and genre matches
- **Genre Distribution**: Visual breakdown of recommended genres

**Key Metrics**:
- Genre Match Accuracy (%)
- Query Track Genre
- Number of Genre Matches

### 2. 📈 PCA Analysis Tab
- **Variance Explanation**: Charts showing individual and cumulative variance explained
- **Component Contributions**: Feature loadings on principal components
- **PCA Space Visualization**: Interactive 2D scatter plot of tracks in PCA space
  - Color-coded by genre
  - Hover information with track details
- **Feature Importance**: Bar chart of feature contributions to PC1

**Visualizations**:
- Explained variance by component
- Feature contributions to PC1 and PC2
- 2D PCA space scatter plot
- Feature importance rankings

### 3. 🔍 Genre Exploration Tab
- **Multi-Genre Selection**: Choose multiple genres to analyze
- **Comparative Analysis**: 
  - Track counts and statistics
  - Audio feature distributions
  - Genre positioning in PCA space
- **Genre Characteristics**: Box plots showing feature distributions

**Insights**:
- Genre-specific audio feature patterns
- Cluster visualization in PCA space
- Cross-genre comparisons

### 4. ℹ️ About Tab
- Research paper references
- Technical stack overview
- Application methodology
- Key insights on PCA and audio features

## 🛠️ Technical Details

### Audio Features Used (11 total)

1. **danceability** (0-1): How suitable a track is for dancing
2. **energy** (0-1): Intensity and activity level
3. **key** (0-11): Pitch of the track
4. **loudness** (dB): Overall loudness
5. **mode** (0/1): Major (1) or minor (0)
6. **speechiness** (0-1): Presence of spoken words
7. **acousticness** (0-1): Confidence of acoustic sound
8. **instrumentalness** (0-1): Lack of vocals
9. **liveness** (0-1): Presence of audience
10. **valence** (0-1): Musical positiveness
11. **tempo** (BPM): Speed of the track

### PCA Methodology

```
Audio Features (11D) 
    ↓
StandardScaler: Mean=0, Std=1
    ↓
PCA: Retain 95% Variance
    ↓
Reduced Space (typically 3-5 components)
    ↓
Cosine Similarity Matrix
    ↓
Genre-Matched Recommendations
```

### Key Algorithms

1. **Standardization**: StandardScaler from scikit-learn
   - Removes scale bias
   - Ensures equal feature importance

2. **PCA Computation**: Full PCA followed by variance-based truncation
   - Identifies optimal component count
   - Retains specified variance threshold

3. **Similarity Metric**: Cosine similarity in PCA space
   - Normalized distance measure
   - Robust to scale differences
   - Efficient computation

4. **Recommendation Engine**:
   - Top-K similar tracks by cosine similarity
   - Genre match classification
   - Accuracy calculation

## 📊 Configuration Options

### Sidebar Controls

1. **Variance Retention Threshold** (80-99%)
   - Default: 95% (as per research)
   - Higher values = more information retained
   - Trade-off: dimensionality increase

2. **Number of Recommendations** (5-20)
   - Default: 10
   - Adjustable based on preference

## 💡 Usage Examples

### Example 1: Find Similar Acoustic Songs
1. Go to **Genre Recommendations** tab
2. Select any acoustic song
3. View PCA similarity scores
4. Check genre match accuracy

### Example 2: Analyze PCA Space
1. Go to **PCA Analysis** tab
2. View explained variance distribution
3. Explore 2D visualization of tracks
4. Identify feature contributions

### Example 3: Compare Genres
1. Go to **Genre Exploration** tab
2. Select 3-5 genres of interest
3. View feature distributions
4. Analyze cluster positioning in PCA space

## 📈 Expected Performance

Based on research papers:
- **Genre Match Accuracy**: ~89% (target metric)
- **Variance Retention**: 95% (default configuration)
- **Dimensionality Reduction**: 60-90% reduction
- **Recommendation Relevance**: High similarity scores correlate with genre matches

## 🔧 Customization

### Modify Audio Features
Edit the `AUDIO_FEATURES` list in `app.py`:
```python
AUDIO_FEATURES = [
    'danceability', 'energy', 'key', 'loudness', 'mode', 
    'speechiness', 'acousticness', 'instrumentalness', 
    'liveness', 'valence', 'tempo'
]
```

### Change Variance Threshold
In `compute_pca()` function, modify the default:
```python
variance_threshold=0.95  # Change to desired value
```

### Add More Visualizations
The app uses Plotly for interactive charts. Add more traces or create new figures following existing patterns.

## 📁 Project Structure

```
EXP10/
├── app.py                 # Main Streamlit application
├── dataset.csv           # Spotify audio features dataset
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🐛 Troubleshooting

### Port Already in Use
```bash
streamlit run app.py --server.port 8502
```

### Data Not Loading
- Ensure `dataset.csv` is in the same directory as `app.py`
- Check file has proper CSV format with headers

### Memory Issues
- Reduce dataset size or use sampling
- Modify the `load_data()` function

### Slow Performance
- Reduce number of tracks shown in visualizations
- Increase variance threshold (fewer components)

## 📚 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | 1.28.1 | Web app framework |
| pandas | 2.0.3 | Data manipulation |
| numpy | 1.24.3 | Numerical computing |
| scikit-learn | 1.3.2 | PCA & similarity metrics |
| plotly | 5.17.0 | Interactive visualizations |

## 🎓 Learning Outcomes

Using this application, you'll understand:
- ✅ How PCA reduces dimensionality while preserving information
- ✅ Audio feature engineering for music analysis
- ✅ Similarity-based recommendation systems
- ✅ Interactive Streamlit applications
- ✅ Data visualization with Plotly
- ✅ Genre classification in music datasets

## 📝 Notes

- The app caches data and PCA models for performance
- All computations are vectorized using NumPy/scikit-learn
- Interactive visualizations enable real-time exploration
- Genre matching is binary (match/no match)

## 🎵 About Spotify Audio Features

Spotify provides 11 audio features per track. These are low-level acoustic properties computed from the raw audio. PCA helps identify which combinations of these features are most discriminative for genre classification and similarity matching.

## 🤝 Contributing

To extend this project:
1. Add new audio feature combinations
2. Implement alternative similarity metrics
3. Add clustering visualizations
4. Include playlist generation
5. Add user feedback mechanism

## 📄 License

This project is for educational purposes as part of ML Experiments (Semester 6).

## 🔗 References

- Spotify Web API Documentation
- scikit-learn PCA Documentation
- arXiv:2310.17655 (Music Recommendation Based on Audio Fingerprint)
- Streamlit Documentation
- Plotly Documentation

---

**Built with 🎵 for ML Experiments**
