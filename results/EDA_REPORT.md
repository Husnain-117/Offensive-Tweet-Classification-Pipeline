# EDA Summary Report - NLP Competition

## Dataset Overview
- **Total Tweets**: 24,783
- **Columns**: 16
- **Missing Values**: None ✅

## Class Distribution

- **Hate Speech**: 1,430 tweets (5.77%)
- **Offensive Language**: 19,190 tweets (77.43%)
- **Neither (Clean)**: 4,163 tweets (16.80%)

### ⚠️ Class Imbalance
- **Imbalance Ratio**: 13.42:1
- **Recommendation**: Use weighted loss or sampling techniques

## Text Characteristics

- **Average Length**: 85.4 characters
- **Average Words**: 14.1 words
- **Max Length**: 754 characters

## Key Insights

1. **Highly Imbalanced Dataset**: Class 1 (Offensive) dominates with ~77.4%
2. **Short Text**: Average tweet length is 14 words - good for transformers
3. **Special Characters**: Exclamation marks and caps may indicate offensive content
4. **Retweets Common**: Many tweets start with 'RT @' - consider special handling

## Recommended Preprocessing

- ✅ Keep capitalization (emotion indicator)
- ✅ Preserve punctuation (!!! indicates intensity)
- ✅ Replace URLs with [URL] token
- ✅ Replace @mentions with [MENTION] token
- ✅ Keep hashtags (contain sentiment)
- ✅ Remove 'RT' prefix but analyze retweet patterns

## Next Steps

1. Implement preprocessing pipeline
2. Fine-tune RoBERTa/DistilBERT model
3. Use class weights or focal loss for imbalance
4. Consider multi-task learning (offensive + hate speech detection)
