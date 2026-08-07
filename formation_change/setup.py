from setuptools import setup
import os
from glob import glob

package_name = 'formation_change'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='you@example.com',
    description='Distributed formation flight with MPC controller',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'drone_node = formation_change.drone_node:main',
        ],
    },
)