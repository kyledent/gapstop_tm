import starfile

def read_settings_override(rootdir, filename):
    settings = dict()
    with open(f'{rootdir}{filename}', 'r') as fid:
        for line in fid.read().splitlines():
            splits = line.split('=')
            if len(splits) == 2:
                key, value = splits
                settings[key] = value
    return settings