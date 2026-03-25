# This file contains shared variable names used across the project.
# Importing this file gives all components access to consistent column references.

class Config:
    # Input Columns
    TICKET_SUMMARY = 'Ticket Summary'
    INTERACTION_CONTENT = 'Interaction content'

    # Type Columns to classify (ignoring Type 1 as it has only one class per file)
    TYPE_COLS = ['Type 2', 'Type 3', 'Type 4']

    # Individual type references
    TYPE_2 = 'Type 2'
    TYPE_3 = 'Type 3'
    TYPE_4 = 'Type 4'

    # Grouped column (Type 1 - single class, used for grouping only)
    GROUPED = 'Type 1'

    # Minimum number of instances a class must have to be kept
    MIN_CLASS_COUNT = 2

    # Random seed for reproducibility
    SEED = 0
