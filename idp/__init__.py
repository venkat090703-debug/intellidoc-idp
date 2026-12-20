"""IntelliDoc IDP - Intelligent Document Processing package.

The package is split into small layers so each one can be tested and
replaced on its own:

    ingestion -> preprocessing -> ocr -> cleaning -> classification
              -> extraction (rules + NER) -> validation -> storage/database

``idp.pipeline.DocumentPipeline`` wires the layers together and
``idp.service`` adds persistence on top for the API and the UI.
"""

__version__ = "1.0.0"
