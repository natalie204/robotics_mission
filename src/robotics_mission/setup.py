from setuptools import find_packages, setup

package_name = 'robotics_mission'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name],
        ),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Natalie',
    maintainer_email='natalie@example.com',
    description='Mission planning and cooperative robot coordination',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'health_check = robotics_mission.health_check_node:main',
        ],
    },
)
