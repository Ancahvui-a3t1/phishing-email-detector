
import re
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin


class URLFeatureExtractor(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        features = []

        suspicious_words = [
            "urgent",
            "verify",
            "password",
            "suspended",
            "winner",
            "claim",
            "bank",
            "reward",
            "immediately",
            "blocked"
        ]

        for email in X:

            email = str(email).lower()

            # Count URLs
            urls = re.findall(
                r'https?://\S+|www\.\S+',
                email
            )

            url_count = len(urls)

            # Count suspicious keywords
            keyword_count = sum(
                email.count(word)
                for word in suspicious_words
            )

            # Count HTTPS URLs
            https_count = len(
                re.findall(r'https://', email)
            )

            # Detect IP-address-like URLs
            ip_url_count = len(
                re.findall(
                    r'https?://(?:\d{1,3}\.){3}\d{1,3}',
                    email
                )
            )

            # Count exclamation marks
            exclamation_count = email.count("!")

            # Check for common URL shorteners
            shortener_count = len(
                re.findall(
                    r'bit\.ly|tinyurl\.com|t\.co',
                    email
                )
            )

            features.append([
                url_count,
                keyword_count,
                https_count,
                ip_url_count,
                exclamation_count,
                shortener_count
            ])

        return np.array(features, dtype=float)
