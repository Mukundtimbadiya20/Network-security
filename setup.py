"""
The setup.py file is an essential part of packaging and distributing pyhton porjects. It is used by
setuptools (or distutils in older python version) to define the configuration of your project, such
as its metadata, dependencies and more.
"""

# Setting up the package by finding __init__.py files
from setuptools import find_packages, setup
from typing import List


def get_requirements() -> List[str]:
    """
    This function will return the list of requirements.
    """
    req_list: List[str] = []
    try:
        with open("requirements.txt", "r") as f:
            # Read files from requirements.txt
            lines = f.readlines()

            # Process each line
            for line in lines:
                requirement = line.strip()

                # ignore empty lines, comments, -e .
                if (
                    requirement
                    and not requirement.startswith("#")
                    and not requirement.startswith("-e .")
                ):
                    req_list.append(requirement)
    except FileNotFoundError:
        print("requirements.txt file not found. No dependencies will be installed.")

    return req_list


setup(
    name="NetworkSecurity",
    version="0.1.0",
    author="Mukund Timbadiya ",
    author_email="mukundtimbadiya@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements(),
)
