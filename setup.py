from setuptools import setup, find_packages

setup(
    name='steam-sentiment-analysis',
    version='0.1.0',
    author='Your Name',
    author_email='your.email@example.com',
    description='A sentiment analysis project for Steam reviews',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'pandas',
        'numpy',
        'scikit-learn',
        'tensorflow',
        'matplotlib',
        'seaborn',
        'nltk',
        'kaggle'
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.6',
)