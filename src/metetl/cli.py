import argparse


def parse_args():
    parser = argparse.ArgumentParser(prog='metetl', description='Met Museum ETL tool')
    subparsers = parser.add_subparsers(dest='command')

    prep_parser = subparsers.add_parser('prepare', help='Подготовить JSON')
    prep_parser.add_argument('--csv', required=True)
    prep_parser.add_argument('--output', required=True)
    prep_parser.add_argument('--num', type=int, default=10)

    proc_parser = subparsers.add_parser('process', help='Скачать и обработать')
    proc_parser.add_argument('--input', required=True)
    proc_parser.add_argument('--output', required=True)
    proc_parser.add_argument('--num', type=int, default=None)

    an_parser = subparsers.add_parser('analyze', help='Анализ CSV')
    an_parser.add_argument('--csv', required=True)
    an_parser.add_argument('--output-dir', required=True)

    return parser.parse_args()