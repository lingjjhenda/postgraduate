from torch.utils.data import DataLoader, Dataset
import pandas as pd
import torch

class UrbanSound8kDataset_speech2(Dataset):
    def __init__(self, us8k_df, transform=None):
        assert isinstance(us8k_df, pd.DataFrame)  # 检测
        assert len(us8k_df.columns) == 3

        self.us8k_df = us8k_df
        self.transform = transform

    def __len__(self):
        return len(self.us8k_df)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()  # tensor转换成python列表

        mix, clean, clean_mel = self.us8k_df.iloc[index]
        return {'mix': mix, 'clean': clean, 'mel': clean_mel}
    


class UrbanSound8kDataset_speech(Dataset):
    def __init__(self, us8k_df, transform=None):
        assert isinstance(us8k_df, pd.DataFrame)  # 检测
        assert len(us8k_df.columns) == 3

        self.us8k_df = us8k_df
        self.transform = transform

    def __len__(self):
        return len(self.us8k_df)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()  # tensor转换成python列表

        mix, clean, clean_mel = self.us8k_df.iloc[index]
        return {'mix': mix, 'clean': clean, 'mel': clean_mel}


def normalize_data_speech(train_df):  # 数据归一化，同时转换成NUMP列表

    train_mix = train_df['mix']
    train_clean = train_df['clean']
    train_mfcc = train_df['mel']
    train_df = pd.DataFrame(zip(train_mix, train_clean, train_mfcc),
                            columns=['mix', 'clean', 'mel'])

    return train_df