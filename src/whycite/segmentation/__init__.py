"""Segmentation: splitting an answer into sentences or claims."""

from whycite.segmentation.base import Segmenter, registry
from whycite.segmentation.regex import RegexSegmenter, WholeAnswerSegmenter, split_sentences

__all__ = ["RegexSegmenter", "Segmenter", "WholeAnswerSegmenter", "registry", "split_sentences"]
