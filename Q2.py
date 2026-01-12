import numpy as np
import pandas as pd

class KNN:
    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """
        Store the training data and labels.
        Parameters:
            X: Training features (numpy array)
            y: Training labels (numpy array)
        """
        self.X_train = X
        self.y_train = y

    def predict_L2(self, X_test, k):
        """
        Predict labels for the test set using L2 (Euclidean) distance.
        Parameters:
            X_test: Test features (numpy array)
            k: Number of neighbors
        Returns:
            y_pred: Predicted labels for X_test (numpy array of +1 or -1)
        """
        # TODO: Implement vectorized L2 distance and majority vote
        X_train_sq=np.sum(self.X_train**2,axis=1)
        X_test_sq=np.sum(X_test**2,axis=1,keepdims=True)
        d=np.sqrt(np.maximum(0,X_train_sq+X_test_sq-2*np.dot(X_test,self.X_train.T)))
        top_k=np.argsort(d,axis=1)[:,:k]
        labels_knn=self.y_train[top_k]
        s=np.sum(labels_knn,axis=1)
        y_pred=np.where(s>=0,1,-1)
        return y_pred

    def predict_L1(self, X_test, k):
        """
        Predict labels for the test set using L1 (Manhattan) distance.
        Parameters:
            X_test: Test features (numpy array)
            k: Number of neighbors
        Returns:
            y_pred: Predicted labels for X_test (numpy array of +1 or -1)
        """
        # TODO: Implement vectorized L1 distance and majority vote
        d=np.abs(self.X_train[None,:,:]-X_test[:,None,:]).sum(axis=2)
        top_k=np.argpartition(d,k,axis=1)[:,:k]
        labels_knn=self.y_train[top_k]
        s=np.sum(labels_knn,axis=1)
        y_pred=np.where(s>=0,1,-1)
        return y_pred

def compute_accuracy(y_true, y_pred):
    """
    Calculate the percentage of correct predictions.
    Parameters:
        y_true: Ground truth labels
        y_pred: Predicted labels
    Returns:
        accuracy: Float representing accuracy
    """
    # TODO: Implement accuracy calculation
    return np.mean(y_pred==y_true)

def standardize(X_train, X_test):
    """
    Standardize features to mean 0 and variance 1.
    Parameters:
        X_train: Raw training features
        X_test: Raw test features
    Returns:
        X_train_std, X_test_std: Standardized feature arrays
    """
    # TODO: Standardize X_test using statistics derived ONLY from X_train
    avg=np.mean(X_train,axis=0)
    stdan=np.std(X_train,axis=0)
    X_test_std=(X_test-avg)/stdan
    X_train_std=(X_train-avg)/stdan

    return X_train_std,X_test_std

def get_pearson_indices(X, y, m):
    """
    Select top m features based on absolute Pearson correlation with label y.
    Parameters:
        X: Feature array
        y: Label array
        m: Number of features to select
    Returns:
        indices: Array of indices for the top m features
    """
    x_avg=np.mean(X,axis=0)
    y_avg=np.mean(y)
    X_c=X-x_avg
    Y_c=y-y_avg
    sum_y=np.sum((Y_c)**2)
    # TODO: Implement vectorized Pearson correlation and return top m indices
    num=np.dot(np.transpose(X_c),Y_c)
    x_ij=np.sum(X_c**2,axis=0)
    r=num/np.sqrt(sum_y*x_ij)
    r=abs(r)
    i=np.argsort(r)[-m:]
    return i

if __name__ == "__main__":
    # you are allowed to use loops here

    # TODO: Load data using pandas
    df_train=pd.read_csv('q2_train.csv')
    df_test=pd.read_csv('q2_test.csv')
    n_features=len(df_train.iloc[0,:])-1
    X_train=df_train.iloc[:,:-1].values
    y_train=df_train.iloc[:,-1].values
    X_test=df_test.iloc[:,:-1].values
    y_test=df_test.iloc[:,-1].values
    
    # TODO: Execute Task A (Vary k, use L2)
    k_values=[1,2,5,10,100]
    for i in k_values:
        knn=KNN(i)
        knn.fit(X_train,y_train)
        y_predict=knn.predict_L2(X_test,i)
        print(i,compute_accuracy(y_test,y_predict))


    # TODO: Execute Task B (Standardize, then vary m for Pearson selection, use k=20, L2)
    X_train_std,X_test_std=standardize(X_train,X_test)
    k=20
    m=0.0
    ind_m=0
    acc1=[]
    for i in range(1,n_features+1):
        ind=get_pearson_indices(X_train_std,y_train,i)
        da_train=X_train_std[:,ind]
        da_test=X_test_std[:,ind]
        knn=KNN(20)
        knn.fit(da_train,y_train)
        y_predict=knn.predict_L2(da_test,k)
        acc=compute_accuracy(y_test,y_predict)
        acc1.append(acc)
        if m<acc:
            m=acc
            ind_m=i
    print(ind_m,m)